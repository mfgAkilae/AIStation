"""Tests for the verified GitHub Releases updater, handoff reliability, and installer/packaging helpers."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import os
import shutil
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import make_icon
from ai_station import __version__, app, installer, updater
from ai_station.config import Config
from tests.isolation import isolated_env


class _FakeResponse:
    def __init__(self, data: bytes, *, url: str = "https://objects.githubusercontent.com/test", headers: dict | None = None):
        self._buf = io.BytesIO(data)
        self._url = url
        self.headers = headers or {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self._buf.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class UpdaterAndPackagingTests(unittest.TestCase):
    def test_version_parsing_and_comparison(self) -> None:
        self.assertTrue(updater.is_newer("v1.1.0", "1.0.0"))
        self.assertTrue(updater.is_newer("1.0.0", "1.0.0-rc.1"))
        self.assertFalse(updater.is_newer("v1.0.0", "1.0.0"))
        self.assertFalse(updater.is_newer("v0.9.9", "1.0.0"))

    def test_expected_asset_names(self) -> None:
        self.assertEqual(updater.expected_asset_name("1.0.0", "windows"), "AI-Station-Setup-1.0.0.exe")
        self.assertEqual(updater.expected_asset_name("1.0.0", "linux"), "AI-Station-1.0.0-x86_64.AppImage")

    def test_parse_sha256_file(self) -> None:
        digest = "a" * 64
        text = f"{digest}  AI-Station-Setup-1.1.0.exe\n"
        self.assertEqual(updater.parse_sha256_file(text, "AI-Station-Setup-1.1.0.exe"), digest)

    def test_pick_release_requires_binary_sha256_https_and_skips_prereleases_on_stable(self) -> None:
        releases = [
            {
                "tag_name": "v1.2.0-rc.1",
                "name": "AI Station v1.2.0-rc.1",
                "prerelease": True,
                "html_url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.2.0-rc.1",
                "body": "Pre-release candidate.",
                "assets": [
                    {
                        "name": "AI-Station-Setup-1.2.0-rc.1.exe",
                        "size": 7_000_000,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.2.0-rc.1/AI-Station-Setup-1.2.0-rc.1.exe",
                    },
                    {
                        "name": "AI-Station-Setup-1.2.0-rc.1.exe.sha256",
                        "size": 95,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.2.0-rc.1/AI-Station-Setup-1.2.0-rc.1.exe.sha256",
                    },
                    {
                        "name": "AI-Station-1.2.0-rc.1.sigstore.json",
                        "size": 9_000,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.2.0-rc.1/AI-Station-1.2.0-rc.1.sigstore.json",
                    },
                ],
            },
            {
                "tag_name": "v1.1.0",
                "name": "AI Station v1.1.0",
                "prerelease": False,
                "html_url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.1.0",
                "body": "Unified improvements.",
                "assets": [
                    {
                        "name": "AI-Station-Setup-1.1.0.exe",
                        "size": 7_000_000,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.0/AI-Station-Setup-1.1.0.exe",
                    },
                    {
                        "name": "AI-Station-Setup-1.1.0.exe.sha256",
                        "size": 95,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.0/AI-Station-Setup-1.1.0.exe.sha256",
                    },
                    {
                        "name": "AI-Station-1.1.0.sigstore.json",
                        "size": 9_000,
                        "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.1.0/AI-Station-1.1.0.sigstore.json",
                    },
                ],
            },
        ]
        # Stable version ignores prerelease and selects v1.1.0
        picked = updater.pick_release(releases, current_version="1.0.0", platform_name="windows")
        self.assertIsNotNone(picked)
        self.assertEqual(picked["version"], "1.1.0")
        # Prerelease user can receive newer prerelease v1.2.0-rc.1
        picked_rc = updater.pick_release(releases, current_version="1.0.0-rc.1", platform_name="windows")
        self.assertIsNotNone(picked_rc)
        self.assertEqual(picked_rc["version"], "1.2.0-rc.1")
        # An explicit channel wins over the installed version. Beta still picks the newest release of all.
        def offered(channel: str, current: str, items: list[dict] = releases) -> str | None:
            found = updater.pick_release(items, current_version=current, platform_name="windows", channel=channel)
            return found and found["version"]

        self.assertEqual(offered("beta", "1.0.0"), "1.2.0-rc.1")
        self.assertEqual(offered("stable", "1.0.0-rc.1"), "1.1.0")
        self.assertIsNone(offered("stable", "1.2.0-rc.1"), "stable must never downgrade an installed beta")
        final = json.loads(json.dumps(releases[0]).replace("1.2.0-rc.1", "1.2.0"))
        final["prerelease"] = False
        self.assertEqual(offered("beta", "1.2.0-rc.1", [*releases, final]), "1.2.0")
        self.assertEqual(offered("stable", "1.2.0-rc.1", [*releases, final]), "1.2.0")
        # A release without its proof of origin is not offered
        unsigned = [dict(releases[1], assets=releases[1]["assets"][:2])]
        self.assertIsNone(offered("stable", "1.0.0", unsigned))
        # Linux asset missing -> None
        self.assertIsNone(updater.pick_release(releases, current_version="1.0.0", platform_name="linux"))
        # Untrusted host rejected
        bad = [dict(releases[1], assets=[
            dict(releases[1]["assets"][0], browser_download_url="https://evil.example/a.exe"),
            *releases[1]["assets"][1:],
        ])]
        self.assertIsNone(updater.pick_release(bad, current_version="1.0.0", platform_name="windows"))

    def test_icon_rendering(self) -> None:
        from ai_station import icon as icon_mod

        png = make_icon.render(64)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(png, icon_mod.render(64))
        ico = make_icon.render_ico()
        self.assertTrue(ico.startswith(b"\x00\x00\x01\x00"))
        self.assertEqual(ico, icon_mod.render_ico())
        svg = icon_mod.render_svg().decode("utf-8")
        self.assertIn("#ab9bff", svg)
        self.assertIn("#18142e", svg)
        # Verify the rendered RGBA buffer uses the new lavender/indigo brand palette
        rgba = icon_mod.render_icon(64)
        pixels = [tuple(rgba[i : i + 4]) for i in range(0, len(rgba), 4)]
        self.assertIn((*icon_mod.BRAND_BG, 255), pixels)
        self.assertIn((*icon_mod.BRAND_FG, 255), pixels)
        manifest = json.loads(icon_mod.web_manifest().decode("utf-8"))
        self.assertEqual(manifest["name"], "AI Station")
        self.assertTrue(any(i["sizes"] == "256x256" for i in manifest["icons"]))

    def test_windows_handoff_script_and_clean_env(self) -> None:
        script = updater._WIN_HANDOFF_PS
        self.assertIn("Quote-WinArg", script)
        self.assertIn(".bak", script)
        self.assertIn("Get-Process -Id $oldPid", script)
        self.assertIn("Get-Process -Id $oldPpid", script)
        self.assertIn("Test-LocalPortOpen", script)
        self.assertIn("AIS_INSTALLED_EXE", script)
        self.assertIn("AIS_INSTALL_MODE", script)
        self.assertIn("AIS_HANDOFF_SCRIPT", script)
        self.assertIn("/VERYSILENT", script)
        self.assertIn("/AISPORTABLE=1", script)
        self.assertIn("AIS_UPDATED_FROM", script)
        self.assertIn("_PYI_*", script)
        self.assertNotIn("Wait-Process -Id $oldPid -Timeout 25", script)

        # Verify clean_handoff_env removes all PyInstaller 6.x & stale handoff vars and _MEIPASS PATH entry
        fake_mei = r"C:\Temp\_MEI12345" if os.name == "nt" else "/tmp/_MEI12345"
        dirty = {
            "PATH": os.pathsep.join([fake_mei, r"C:\Windows\System32" if os.name == "nt" else "/usr/bin"]),
            "_PYI_APPLICATION_HOME_DIR": fake_mei,
            "_PYI_ARCHIVE_FILE": r"C:\Apps\AI-Station.exe",
            "_PYI_PARENT_PROCESS_LEVEL": "1",
            "_PYI_SPLASH_IPC": "123",
            "_MEIPASS2": fake_mei,
            "AIS_OLD_PID": "999",
            "AIS_UPDATED_FROM": "1.0.7",
            "APPDIR": "/tmp/.mount_abc",
            "KEEP_ME": "yes",
        }
        with mock.patch.object(sys, "_MEIPASS", fake_mei, create=True):
            win_clean = updater.clean_handoff_env(dirty, is_windows=True)
            lin_clean = updater.clean_handoff_env(dirty, is_windows=False)
        for cleaned in (win_clean, lin_clean):
            self.assertEqual(cleaned["KEEP_ME"], "yes")
            self.assertNotIn("_PYI_APPLICATION_HOME_DIR", cleaned)
            self.assertNotIn("_PYI_ARCHIVE_FILE", cleaned)
            self.assertNotIn("_PYI_PARENT_PROCESS_LEVEL", cleaned)
            self.assertNotIn("_PYI_SPLASH_IPC", cleaned)
            self.assertNotIn("_MEIPASS2", cleaned)
            self.assertNotIn("AIS_OLD_PID", cleaned)
            self.assertNotIn("AIS_UPDATED_FROM", cleaned)
            self.assertNotIn(fake_mei, cleaned["PATH"])
        self.assertNotIn("APPDIR", lin_clean)

    def test_spawn_handoff_windows_uses_file_not_encoded_command_and_detects_inno(self) -> None:
        with isolated_env() as root:
            staged = root / "updates" / "AI-Station-Setup-1.1.1.exe"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(b"MZ" + b"\x00" * 128 + b"Inno Setup Setup Data (6.4.0)" + b"\x00" * 64)
            self.assertTrue(updater.is_inno_setup_installer(staged))

            plain = root / "updates" / "plain.exe"
            plain.write_bytes(b"MZ" + b"\x00" * 256)
            self.assertFalse(updater.is_inno_setup_installer(plain))

            captured: dict = {}

            def _fake_popen(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return mock.MagicMock()

            with (
                mock.patch.object(os, "name", "nt"),
                mock.patch.object(updater.subprocess, "Popen", side_effect=_fake_popen),
            ):
                updater.spawn_handoff(
                    staged,
                    12345,
                    ["--lan"],
                    install_target=root / "Programs" / "AI-Station.exe",
                    old_parent_pid=12300,
                    station_port=8013,
                    old_version="1.1.0",
                    handoff_log=root / "update-handoff.log",
                )

            cmd = captured["cmd"]
            kwargs = captured["kwargs"]
            self.assertNotIn("-EncodedCommand", cmd)
            self.assertNotIn("-WindowStyle", cmd)
            self.assertIn("-ExecutionPolicy", cmd)
            self.assertIn("RemoteSigned", cmd)
            self.assertIn("-File", cmd)
            script_path = Path(cmd[cmd.index("-File") + 1])
            self.assertTrue(script_path.is_file())
            self.assertEqual(script_path.suffix.lower(), ".ps1")
            self.assertIn("Quote-WinArg", script_path.read_text(encoding="utf-8"))
            detached = getattr(subprocess, "DETACHED_PROCESS", 0x8)
            self.assertEqual(kwargs["creationflags"] & detached, 0)
            self.assertEqual(kwargs["env"]["AIS_OLD_PID"], "12345")
            self.assertEqual(kwargs["env"]["AIS_OLD_PPID"], "12300")
            self.assertEqual(kwargs["env"]["AIS_STATION_PORT"], "8013")
            self.assertEqual(kwargs["env"]["AIS_UPDATED_FROM"], "1.1.0")
            self.assertEqual(kwargs["env"]["AIS_INSTALL_MODE"], "inno")
            self.assertEqual(kwargs["env"]["AIS_HANDOFF_SCRIPT"], str(script_path))
            self.assertTrue(kwargs["env"]["AIS_INSTALLED_EXE"].endswith("AI-Station.exe"))

            # cleanup_old_updates removes orphaned handoff scripts in parent data dir
            updater.cleanup_old_updates(root / "updates")
            self.assertFalse(script_path.exists())

    @unittest.skipUnless(os.name == "nt", "Live Windows PowerShell handoff test runs on Windows only")
    def test_windows_handoff_real_powershell_executes_replaces_and_launches(self) -> None:
        """End-to-end Windows test: verifies PowerShell 5.1 actually runs, waits for exit, replaces target .exe, strips _PYI_*, and launches."""
        with isolated_env() as root:
            # Spawn a short-lived dummy "old" process that exits after 0.25s
            old_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(0.25)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=updater.NO_WINDOW,
            )
            marker = root / "launched.json"
            helper_py = root / "record_launch.py"
            helper_py.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                f"Path(r'{marker}').write_text(json.dumps({{\n"
                "  'argv': sys.argv[1:],\n"
                "  'updated_from': os.environ.get('AIS_UPDATED_FROM', ''),\n"
                "  'has_pyi': any(k.upper().startswith('_PYI_') for k in os.environ),\n"
                "  'has_old_pid': 'AIS_OLD_PID' in os.environ,\n"
                "}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            # Copy the real base python.exe (not a venv launcher stub that requires pyvenv.cfg)
            py_src = Path(sys.base_prefix) / "python.exe"
            if not py_src.is_file():
                py_src = Path(sys.executable)
            staged = root / "updates" / "AI-Station-Setup-1.0.9.exe"
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py_src, staged)
            installed_target = root / "Programs" / "AI Station" / "AI-Station.exe"
            installed_target.parent.mkdir(parents=True, exist_ok=True)
            installed_target.write_bytes(b"OLD_VERSION_EXE")
            handoff_log = root / "update-handoff.log"

            # Inject dirty _PYI_* vars to verify handoff strips them end-to-end, plus PYTHONHOME/PATH so copied exe finds python DLL
            py_dir = str(py_src.parent)
            with mock.patch.dict(os.environ, {
                "PATH": py_dir + os.pathsep + os.environ.get("PATH", ""),
                "PYTHONHOME": sys.base_prefix,
                "_PYI_APPLICATION_HOME_DIR": r"C:\NonExistent\_MEI999",
                "_PYI_ARCHIVE_FILE": str(installed_target),
                "_PYI_PARENT_PROCESS_LEVEL": "1",
            }):
                handoff_proc = updater.spawn_handoff(
                    staged,
                    old_proc.pid,
                    [str(helper_py), "--flag", "value with spaces"],
                    install_target=installed_target,
                    old_version="1.0.8",
                    handoff_log=handoff_log,
                )

            old_proc.wait(timeout=10)
            handoff_proc.wait(timeout=20)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not marker.is_file():
                time.sleep(0.1)

            log_text = handoff_log.read_text(encoding="utf-8", errors="replace") if handoff_log.is_file() else "(no log)"
            # Give the short-lived child a moment to fully exit so TemporaryDirectory cleanup never hits WinError 5
            time.sleep(0.35)
            self.assertTrue(
                marker.is_file(),
                f"Handoff did not launch target. Log:\n{log_text}",
            )
            result = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(result["updated_from"], "1.0.8")
            self.assertFalse(result["has_pyi"])
            self.assertFalse(result["has_old_pid"])
            self.assertEqual(result["argv"], ["--flag", "value with spaces"])
            bak = installed_target.parent / "AI-Station.exe.bak"
            self.assertFalse(bak.exists())
            self.assertEqual(installed_target.read_bytes(), py_src.read_bytes())
            self.assertIn("Launched PID=", log_text)
            # Handoff .ps1 script self-cleans in finally block
            self.assertEqual(list(root.glob("update-handoff*.ps1")), [])

    @unittest.skipUnless(os.name == "nt", "Live Windows Inno Setup handoff test runs on Windows only")
    def test_windows_handoff_inno_mode_runs_silent_installer_and_launches(self) -> None:
        """End-to-end Windows test: verifies inno mode runs silent installer args, waits for completion, and launches installed exe."""
        with isolated_env() as root:
            old_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(0.2)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=updater.NO_WINDOW,
            )
            setup_args_file = root / "setup-args.txt"
            marker = root / "launched-inno.json"
            helper_py = root / "record_inno_launch.py"
            helper_py.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                f"Path(r'{marker}').write_text(json.dumps({{\n"
                "  'argv': sys.argv[1:],\n"
                "  'updated_from': os.environ.get('AIS_UPDATED_FROM', ''),\n"
                "  'has_install_mode': 'AIS_INSTALL_MODE' in os.environ,\n"
                "}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            py_src = Path(sys.base_prefix) / "python.exe"
            if not py_src.is_file():
                py_src = Path(sys.executable)
            installed_target = root / "Programs" / "AI Station" / "AI-Station.exe"
            installed_target.parent.mkdir(parents=True, exist_ok=True)
            # Mock Inno Setup executable (.cmd stub invoked by Start-Process -Wait)
            fake_setup = root / "updates" / "AI-Station-Setup-1.1.1.cmd"
            fake_setup.parent.mkdir(parents=True, exist_ok=True)
            fake_setup.write_text(
                "@echo off\r\n"
                f"echo %*>\"{setup_args_file}\"\r\n"
                f"copy /Y \"{py_src}\" \"{installed_target}\" >nul\r\n"
                "exit /b 0\r\n",
                encoding="utf-8",
            )
            handoff_log = root / "update-handoff-inno.log"
            py_dir = str(py_src.parent)
            with mock.patch.dict(os.environ, {
                "PATH": py_dir + os.pathsep + os.environ.get("PATH", ""),
                "PYTHONHOME": sys.base_prefix,
            }):
                handoff_proc = updater.spawn_handoff(
                    fake_setup,
                    old_proc.pid,
                    [str(helper_py), "--lan"],
                    install_target=installed_target,
                    install_mode="inno",
                    old_version="1.1.0",
                    handoff_log=handoff_log,
                )

            old_proc.wait(timeout=10)
            handoff_proc.wait(timeout=20)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not marker.is_file():
                time.sleep(0.1)

            log_text = handoff_log.read_text(encoding="utf-8", errors="replace") if handoff_log.is_file() else "(no log)"
            time.sleep(0.35)
            self.assertTrue(setup_args_file.is_file(), f"Mock Inno Setup did not run. Log:\n{log_text}")
            passed_args = setup_args_file.read_text(encoding="utf-8", errors="replace")
            self.assertIn("/VERYSILENT", passed_args)
            self.assertIn("/SUPPRESSMSGBOXES", passed_args)
            self.assertIn("/NORESTART", passed_args)
            self.assertIn("/SP-", passed_args)
            self.assertIn(f"/DIR={installed_target.parent}", passed_args)
            self.assertTrue(marker.is_file(), f"Handoff did not launch installed target. Log:\n{log_text}")
            result = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(result["updated_from"], "1.1.0")
            self.assertFalse(result["has_install_mode"])
            self.assertEqual(result["argv"], ["--lan"])
            self.assertEqual(list(root.glob("update-handoff*.ps1")), [])

    def test_onedir_and_inno_installer_guards_and_version_info_script(self) -> None:
        with isolated_env() as root:
            # 1. --onedir bundle is recognized and never triggers legacy single-file self-copy
            app_dir = root / "CustomInstall" / "AI Station"
            (app_dir / "_internal").mkdir(parents=True)
            fake_exe = app_dir / "AI-Station.exe"
            fake_exe.write_bytes(b"MZ")
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "executable", str(fake_exe)),
            ):
                self.assertTrue(installer.is_onedir())
                self.assertFalse(installer.install_needed())
                # With unins000.exe present, Inno Setup owns registration & installed detection
                (app_dir / "unins000.exe").write_bytes(b"MZ")
                if os.name == "nt":
                    self.assertTrue(installer.is_inno_installed())
                    self.assertTrue(installer.is_installed())
                    self.assertFalse(installer.registration_needed())

            # 2. Migration artifact cleanup removes legacy v1.1.0 migrating file
            mig = app_dir / installer.MIGRATING_SETUP_NAME
            mig.write_bytes(b"old")
            installer.cleanup_migration_artifacts(app_dir)
            if os.name == "nt":
                self.assertFalse(mig.exists())

            # 3. windows/make_version_info.py produces valid Python VSVersionInfo with correct codepage
            repo_root = Path(__file__).resolve().parent.parent
            mvi_path = repo_root / "windows" / "make_version_info.py"
            spec = importlib.util.spec_from_file_location("test_make_version_info", mvi_path)
            assert spec is not None and spec.loader is not None
            mvi = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mvi)
            self.assertEqual(mvi.parse_version_quad("1.1.1"), (1, 1, 1, 0))
            self.assertEqual(mvi.parse_version_quad("1.2.0-rc.3"), (1, 2, 0, 3))
            rendered = mvi.render_version_info("1.1.1")
            ast.parse(rendered)
            self.assertIn("filevers=(1, 1, 1, 0)", rendered)
            self.assertIn("StringStruct('ProductName', 'AI Station')", rendered)
            self.assertIn("VarStruct('Translation', [1033, 1200])", rendered)

            # 4. windows/ai-station.iss preserves per-user install, portable flag, and safe v1.1.0 migration re-launch
            iss_text = (repo_root / "windows" / "ai-station.iss").read_text(encoding="utf-8")
            self.assertIn("PrivilegesRequired=lowest", iss_text)
            self.assertIn("AppId=AIStation", iss_text)
            self.assertIn("Uninstallable=not IsPortableInstall", iss_text)
            self.assertIn("function InitializeSetup(): Boolean;", iss_text)
            self.assertIn("LoadStringFromLockedFile", iss_text)
            self.assertIn("SaveStringToFile", iss_text)
            self.assertIn("/AISMIGTARGET=", iss_text)
            self.assertNotIn("CopyFile(SrcExe", iss_text)
            self.assertNotIn("RenameFile(TargetExe", iss_text)
            self.assertIn("skipifsilent", iss_text)

    def test_update_checker_etag_304_retry_download_and_cancel(self) -> None:
        with isolated_env():
            payload_bytes = b"fake-installer-binary-payload-v1.0.9"
            payload_sha = hashlib.sha256(payload_bytes).hexdigest()
            rel_json = json.dumps([
                {
                    "tag_name": "v1.0.9",
                    "name": "AI Station v1.0.9",
                    "html_url": "https://github.com/mfgAkilae/AIStation/releases/tag/v1.0.9",
                    "body": "Reliable auto-update.",
                    "assets": [
                        {
                            "name": updater.expected_asset_name("1.0.9"),
                            "size": len(payload_bytes),
                            "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.0.9/" + updater.expected_asset_name("1.0.9"),
                        },
                        {
                            "name": updater.expected_asset_name("1.0.9") + ".sha256",
                            "size": 95,
                            "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.0.9/" + updater.expected_asset_name("1.0.9") + ".sha256",
                        },
                        {
                            "name": "AI-Station-1.0.9.sigstore.json",
                            "size": 9_000,
                            "browser_download_url": "https://github.com/mfgAkilae/AIStation/releases/download/v1.0.9/AI-Station-1.0.9.sigstore.json",
                        },
                    ],
                }
            ]).encode("utf-8")

            checker = updater.UpdateChecker(enabled=True, current_version="1.0.8", allow_self_update=True)

            # 1. First check returns 200 + ETag
            with mock.patch.object(updater, "_http_open", return_value=_FakeResponse(rel_json, headers={"ETag": '"etag-1"'})):
                snap1 = checker.check_sync(manual=False)
            self.assertEqual(snap1["status"], "available")
            self.assertEqual(snap1["latest"], "1.0.9")

            # 2. Second non-manual check sends If-None-Match and preserves release on 304
            def _open_304(url, headers=None, timeout=30):
                self.assertEqual((headers or {}).get("If-None-Match"), '"etag-1"')
                raise urllib.error.HTTPError(url, 304, "Not Modified", {}, None)

            with mock.patch.object(updater, "_http_open", side_effect=_open_304):
                snap2 = checker.check_sync(manual=False)
            self.assertEqual(snap2["status"], "available")
            self.assertEqual(snap2["latest"], "1.0.9")

            # 3. Download retries once on transient URLError, verifies SHA-256, and invokes on_ready
            dl_calls = {"bin": 0}
            ready_paths: list[Path] = []
            ready_ev = threading.Event()

            def _open_install(url, headers=None, timeout=30):
                if url.endswith(".sha256"):
                    return _FakeResponse(f"{payload_sha}  {updater.expected_asset_name('1.0.9')}\n".encode("ascii"))
                if url.endswith(".sigstore.json"):
                    return _FakeResponse(b"proof")
                dl_calls["bin"] += 1
                if dl_calls["bin"] == 1:
                    raise urllib.error.URLError("transient reset")
                return _FakeResponse(payload_bytes)

            def _on_ready(p: Path) -> None:
                ready_paths.append(p)
                ready_ev.set()

            # Without a valid proof of origin nothing is downloaded or started
            with mock.patch.object(updater, "_http_open", side_effect=_open_install):
                checker._run_install(dict(checker.release), _on_ready)
            self.assertEqual(checker.snapshot()["status"], "error")
            self.assertIn("origin could not be confirmed", checker.snapshot()["error"])
            self.assertEqual((dl_calls["bin"], ready_paths), (0, []))
            self.assertEqual(list(updater.updates_dir().iterdir()), [])

            with (
                mock.patch.object(updater, "_http_open", side_effect=_open_install),
                mock.patch.object(updater.time, "sleep", return_value=None),
                mock.patch.object(updater.provenance, "verify") as verified,
            ):
                res = checker.start_install(_on_ready)
                self.assertTrue(res["ok"])
                self.assertTrue(ready_ev.wait(timeout=5.0))

            self.assertEqual(dl_calls["bin"], 2)
            verified.assert_called_once_with("proof", "v1.0.9", updater.expected_asset_name("1.0.9"), payload_sha)
            self.assertEqual(len(ready_paths), 1)
            self.assertTrue(ready_paths[0].is_file())
            self.assertEqual(ready_paths[0].read_bytes(), payload_bytes)
            self.assertEqual(checker.snapshot()["status"], "restarting")

    def test_release_checks_and_installs_are_mutually_exclusive(self) -> None:
        checker = updater.UpdateChecker(allow_self_update=True)
        checker.release = {"version": "1.1.0", "url": "", "asset_url": ""}
        checker.status = "available"
        with (
            mock.patch.object(updater.threading, "Thread") as thread,
            mock.patch.object(updater, "open_release_api", return_value=_FakeResponse(b"[]")) as api,
        ):
            self.assertTrue(checker.check_async())
            self.assertFalse(checker.start_install(mock.Mock())["ok"])
            self.assertEqual(checker.snapshot()["status"], "checking")
            thread.assert_called_once()
            worker = thread.call_args.kwargs
            with mock.patch.object(updater, "pick_release", return_value=checker.release):
                worker["target"](**worker["kwargs"])
            self.assertTrue(checker.start_install(mock.Mock())["ok"])
            self.assertFalse(checker.check_async(manual=True))
            self.assertEqual(checker.check_sync()["status"], "downloading")
            self.assertFalse(checker.start_install(mock.Mock())["ok"])
            api.assert_called_once()
            self.assertEqual(thread.call_count, 2)

    def test_channel_switch_during_unsuccessful_install_drops_beta_and_etag(self) -> None:
        for enabled in (True, False):
            for failure in (InterruptedError(), OSError("offline"), updater.provenance.ProvenanceError("invalid")):
                with self.subTest(enabled=enabled, failure=type(failure).__name__):
                    cfg = Config(update_channel="beta")
                    checker = updater.UpdateChecker(enabled=enabled, config=cfg, allow_self_update=True)
                    checker.release = {
                        "version": "1.1.0-rc.1", "url": "", "asset_url": "",
                        "asset_name": "test.AppImage", "sha256_url": "test.sha256",
                    }
                    checker.status = "available"
                    checker._etag = '"beta-list"'
                    checker.dismiss()
                    ready = mock.Mock()
                    with (
                        mock.patch.object(updater.threading, "Thread") as thread,
                        mock.patch.object(checker, "_fetch_text_with_retry", side_effect=failure),
                        mock.patch.object(updater, "open_release_api", return_value=_FakeResponse(b"[]")) as api,
                    ):
                        self.assertTrue(checker.start_install(ready)["ok"])
                        install = thread.call_args.kwargs
                        cfg.update_channel = "stable"
                        checker.channel_changed()
                        thread.assert_called_once()
                        self.assertEqual(checker.snapshot()["status"], "downloading")
                        self.assertIsNotNone(checker.release)
                        install["target"](*install["args"])
                        ready.assert_not_called()
                        self.assertEqual((checker.release, checker._etag, checker.dismissed_version), (None, "", ""))
                        self.assertIsNone(checker.snapshot()["progress"])
                        self.assertFalse(checker.start_install(ready)["ok"])
                        if enabled:
                            self.assertEqual(thread.call_count, 2)
                            check = thread.call_args.kwargs
                            check["target"](**check["kwargs"])
                            self.assertNotIn("If-None-Match", api.call_args.args[1])
                            self.assertEqual(checker.snapshot()["status"], "up_to_date")
                        else:
                            thread.assert_called_once()
                            api.assert_not_called()
                            expected = "idle" if isinstance(failure, InterruptedError) else "error"
                            self.assertEqual(checker.snapshot()["status"], expected)

    def test_changing_the_channel_forgets_the_old_offer_and_checks_again(self) -> None:
        cfg = Config()
        checker = updater.UpdateChecker(enabled=True, config=cfg, current_version="1.0.0")
        self.assertEqual(checker.channel, "stable")
        self.assertEqual(updater.UpdateChecker(config=cfg, current_version="1.0.0-rc.1").channel, "beta")
        cfg.update_channel = "beta"
        checker.release, checker.status, checker._etag = {"version": "1.1.0"}, "available", '"stable-list"'
        with mock.patch.object(checker, "check_async") as check:
            checker.channel_changed()
            check.assert_called_once_with()
            self.assertEqual((checker.release, checker._etag), (None, ""))
            self.assertEqual(checker.snapshot()["channel"], "beta")
            # A running installation is never interrupted
            checker.release, checker.status = {"version": "1.1.0"}, "downloading"
            checker.channel_changed()
            self.assertIsNotNone(checker.release)
            check.assert_called_once_with()

    def test_installer_replace_retry_and_linux_atomic_rollback(self) -> None:
        with isolated_env() as root:
            # 1. _replace_with_retry survives transient PermissionError
            src = root / "new.tmp"
            dst = root / "AI-Station.exe"
            src.write_bytes(b"new-bin")
            dst.write_bytes(b"old-bin")
            real_replace = os.replace
            attempts = {"n": 0}

            def _flaky_replace(a, b):
                attempts["n"] += 1
                if attempts["n"] < 3:
                    raise PermissionError("locked by Defender")
                return real_replace(a, b)

            with (
                mock.patch.object(installer.os, "replace", side_effect=_flaky_replace),
                mock.patch.object(installer.time, "sleep", return_value=None),
            ):
                installer._replace_with_retry(src, dst, attempts=5, delay=0.01)
            self.assertEqual(attempts["n"], 3)
            self.assertEqual(dst.read_bytes(), b"new-bin")

            # 2. Linux install_linux_app restores backup if staging.rename fails
            fake_home = root / "home"
            source = root / "appimage_src"
            (source / "python").mkdir(parents=True)
            (source / "AppRun").write_text("#!/bin/sh\n", encoding="utf-8")
            (source / "ai-station.png").write_bytes(make_icon.render(32))
            old_app = fake_home / ".local" / "share" / "ai-station" / "app"
            old_app.mkdir(parents=True)
            (old_app / "MARKER").write_text("previous-install", encoding="utf-8")

            real_rename = Path.rename

            def _fail_second_rename(self_path: Path, target: Path):
                if self_path.name == "app.new":
                    raise OSError("simulated rename failure")
                return real_rename(self_path, target)

            with (
                mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(fake_home / ".local" / "share")}),
                mock.patch.object(Path, "home", return_value=fake_home),
                mock.patch.object(Path, "rename", _fail_second_rename),
            ):
                with self.assertRaises(OSError):
                    installer.install_linux_app(source)
            self.assertTrue((old_app / "MARKER").is_file())
            self.assertEqual((old_app / "MARKER").read_text(encoding="utf-8"), "previous-install")

    def test_linux_handover_repairs_interrupted_registration_without_replacing_app(self) -> None:
        with isolated_env() as root:
            source = root / "mount"
            paths = {name: root / name / name for name in ("app", "launcher", "desktop", "icon")}
            for folder in (source, paths["app"]):
                folder.mkdir(parents=True)
                (folder / installer.BUILD_FILE).write_text("1.2.3", encoding="utf-8")
                (folder / installer.START_FILE).write_bytes(b"start")
                (folder / "ai-station.png").write_bytes(b"icon")
            start = str(paths["app"] / installer.START_FILE)
            with (
                mock.patch.object(installer, "linux_paths", return_value=paths),
                mock.patch.object(installer, "image_dir", return_value=source),
                mock.patch.object(installer.shutil, "copytree") as copytree,
                mock.patch.object(installer.os, "execve") as execute,
            ):
                for missing in (None, "launcher", "desktop", "icon"):
                    if missing:
                        paths[missing].unlink()
                    execute.reset_mock()
                    self.assertIsNone(installer.linux_handover(["--test"]))
                    execute.assert_called_once_with(start, [start, "--test"], mock.ANY)
                    self.assertIn(start, paths["launcher"].read_text(encoding="utf-8"))
                    self.assertEqual(paths["desktop"].read_text(encoding="utf-8"), installer.desktop_entry(str(paths["launcher"])))
                    self.assertEqual(paths["icon"].read_bytes(), b"icon")
                paths["icon"].unlink()
                execute.reset_mock()
                with mock.patch.object(installer.shutil, "copyfile", side_effect=PermissionError("read-only")):
                    self.assertIsNone(installer.linux_handover([]))
                execute.assert_called_once_with(start, [start], mock.ANY)
                copytree.assert_not_called()

    def test_update_http_endpoints_and_settings_sync(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Dashboard includes progress bar, cancel button, and reload-without-bye guard
                with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                with urllib.request.urlopen(f"{base}/dashboard.js", timeout=5) as r:
                    script = r.read().decode("utf-8")
                self.assertIn("updateProgressTrack", html)
                self.assertIn("btnCancelUpdate", html)
                self.assertIn("updateCheckNote", html)
                self.assertIn("btnSettingsInstallUpdate", html)
                self.assertIn("btnSettingsCancelUpdate", html)
                self.assertIn("settingsUpdateProgressTrack", html)
                self.assertIn("settingsUpdateLink", html)
                self.assertIn("suppressBye", script)

                # /api/update/cancel sets cancelled flag cleanly
                station.updates.status = "downloading"
                req = urllib.request.Request(f"{base}/api/update/cancel", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                self.assertTrue(station.updates._cancelled)

                # Toggling check_updates in /api/settings syncs station.updates.enabled (non-mock)
                station.config.mock = False
                with mock.patch.object(station.updates, "check_async") as chk:
                    req2 = urllib.request.Request(
                        f"{base}/api/settings",
                        data=json.dumps({"check_updates": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=5) as r:
                        self.assertEqual(r.status, 200)
                    self.assertFalse(station.updates.enabled)
                    chk.assert_not_called()

                    req3 = urllib.request.Request(
                        f"{base}/api/settings",
                        data=json.dumps({"check_updates": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req3, timeout=5) as r:
                        self.assertEqual(r.status, 200)
                    self.assertTrue(station.updates.enabled)
                    chk.assert_called_once()
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_ubuntu_and_nixos_linux_packaging_driver_paths_and_flake(self) -> None:
        from ai_station import config
        from ai_station.engines import llamacpp as llama_engine

        repo_root = Path(__file__).resolve().parent.parent

        # 1. linux_ld_library_path prepends engine libs, appends NixOS /run/opengl-driver/lib + NIX_LD_LIBRARY_PATH, deduplicates
        with (
            mock.patch.object(Path, "is_dir", return_value=True),
            mock.patch.dict(os.environ, {"NIX_LD_LIBRARY_PATH": "/nix/store/gcc-lib:/run/opengl-driver/lib"}, clear=False),
        ):
            ld = config.linux_ld_library_path(
                "/usr/local/lib:/opt/ai-station/engine",
                "/opt/ai-station/engine",
                driver_dirs=("/run/opengl-driver/lib",),
            )
        parts = ld.split(":")
        self.assertEqual(parts, [
            "/opt/ai-station/engine",
            "/usr/local/lib",
            "/run/opengl-driver/lib",
            "/nix/store/gcc-lib",
        ])

        # 2. Read-only Nix store / system install dir never becomes default storage_dir on Linux
        with tempfile.TemporaryDirectory() as td:
            fake_data = Path(td) / "xdg-data"
            fake_ro = Path(td) / "ro-store"
            with (
                mock.patch.object(config.installer, "is_packaged", return_value=False),
                mock.patch.object(config, "app_dir", return_value=fake_ro),
                mock.patch.object(config, "_is_writable_dir", return_value=False),
                mock.patch.object(config, "data_dir", return_value=fake_data),
                mock.patch.object(config.os, "name", "posix"),
            ):
                self.assertEqual(config.suggest_storage_dir(), str(fake_data))

        # 3. llamacpp resolve_ggml_device & _common_env set LD_LIBRARY_PATH on Linux Vulkan too (Ubuntu + NixOS)
        with tempfile.TemporaryDirectory() as td:
            srv = Path(td) / "llama-server"
            srv.write_bytes(b"")
            captured: dict = {}

            def _fake_run(cmd, **kwargs):
                captured["env"] = kwargs.get("env") or {}
                return mock.Mock(returncode=0, stdout="Available devices:\n  Vulkan0: AMD Radeon RX 6800 XT\n", stderr="")

            with (
                mock.patch.object(llama_engine.sys, "platform", "linux"),
                mock.patch.object(llama_engine.subprocess, "run", side_effect=_fake_run),
            ):
                dev = llama_engine.resolve_ggml_device(srv, {"name": "AMD Radeon RX 6800 XT"}, "vulkan")
            self.assertEqual(dev, "Vulkan0")
            self.assertIn(str(srv.parent), captured["env"].get("LD_LIBRARY_PATH", ""))

            with mock.patch.object(llama_engine.sys, "platform", "linux"):
                cenv = llama_engine._common_env(config.Config(), srv, "vulkan", 0, None)
            self.assertIn(str(srv.parent), cenv.get("LD_LIBRARY_PATH", ""))

        # 4. packaging/AppRun, updater handoff, installer launcher, and flake.nix cover Ubuntu 24.04 + NixOS
        apprun = (repo_root / "packaging" / "AppRun").read_text(encoding="utf-8")
        self.assertIn("/run/opengl-driver/lib", apprun)
        self.assertIn("NIX_LD_LIBRARY_PATH", apprun)
        self.assertIn("/run/opengl-driver/share", apprun)
        self.assertIn("APPIMAGE_EXTRACT_AND_RUN=1", updater._LINUX_HANDOFF_SH)
        self.assertIn("/etc/NIXOS", updater._LINUX_HANDOFF_SH)

        flake = (repo_root / "flake.nix").read_text(encoding="utf-8")
        self.assertIn("buildFHSEnv", flake)
        self.assertIn("python312", flake)
        self.assertIn("ps.psutil", flake)
        self.assertIn("vulkan-loader", flake)
        self.assertIn("/run/opengl-driver/lib", flake)
        self.assertIn("run-station.py", flake)
        target_pkgs_match = re.search(r"targetPkgs\s*=\s*p:\s*with\s+p;\s*\[(.*?)\];", flake, re.S)
        self.assertIsNotNone(target_pkgs_match)
        target_pkgs = target_pkgs_match.group(1)
        self.assertIn("iproute2", target_pkgs)
        self.assertIn("libsecret", target_pkgs)

    def test_nixos_linux_launcher_uses_steam_run_only_and_warns_without_fhs(self) -> None:
        with isolated_env() as root:
            paths = {
                "app": root / "app",
                "launcher": root / "bin" / "ai-station",
                "desktop": root / "applications" / "ai-station.desktop",
                "icon": root / "icons" / "ai-station.png",
            }
            paths["app"].mkdir(parents=True)
            (paths["app"] / installer.START_FILE).write_text("#!/bin/sh\n", encoding="utf-8")
            (paths["app"] / "ai-station.png").write_bytes(b"PNG")
            installer._register_linux_app(paths)
            launcher_text = paths["launcher"].read_text(encoding="utf-8")
            self.assertIn("steam-run", launcher_text)
            self.assertNotIn("appimage-run", launcher_text)
            self.assertIn("nix run", launcher_text)
            self.assertIn("nix-ld", launcher_text)
            self.assertIn(">&2", launcher_text)

    def test_windows_powershell_helper_uses_utf8_encoding_and_prelude(self) -> None:
        captured: dict = {}

        def _fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(installer.subprocess, "run", side_effect=_fake_run):
            installer._powershell("Write-Output 'ok'", AIS_TEST_VAR="üäö")

        cmd = captured["cmd"]
        kwargs = captured["kwargs"]
        self.assertEqual(kwargs.get("encoding"), "utf-8")
        self.assertEqual(kwargs.get("errors"), "replace")
        self.assertTrue(kwargs.get("text"))
        script_arg = cmd[cmd.index("-Command") + 1]
        self.assertTrue(
            script_arg.startswith("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);"),
            script_arg,
        )
        self.assertIn("Write-Output 'ok'", script_arg)
        self.assertEqual(kwargs["env"]["AIS_TEST_VAR"], "üäö")

        if os.name == "nt":
            with self.assertRaises(OSError) as ctx:
                installer._powershell("Write-Error 'Profil üäö日本語 fehlerhaft'; exit 1")
            self.assertIn("üäö日本語", str(ctx.exception))

    def test_release_files_carry_the_app_version(self) -> None:
        root = Path(__file__).resolve().parents[1]
        found = {
            "flake.nix": re.findall(r'^\s*version = "([^"]+)";', (root / "flake.nix").read_text(encoding="utf-8"), re.M),
            "ai-station.iss": re.findall(
                r'#define MyAppVersion "([^"]+)"', (root / "windows" / "ai-station.iss").read_text(encoding="utf-8")),
            "README.md": re.findall(
                r"(?:Download AI Station v|AI-Station-Setup-|AI-Station-)(\d+\.\d+\.\d+(?:-[A-Za-z0-9]+\.\d+)?)",
                (root / "README.md").read_text(encoding="utf-8")),
        }
        if "-" in __version__:
            # The README keeps pointing at the last stable release while a beta is out.
            readme_versions = found.pop("README.md")
            self.assertTrue(readme_versions, "README.md must identify a stable release")
            self.assertFalse([v for v in readme_versions if "-" in v], "README.md must link to stable releases")
        for name, versions in found.items():
            self.assertEqual(set(versions), {__version__}, name)

    def test_release_builds_only_use_pinned_tools(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for workflow in (root / ".github" / "workflows").glob("*.yml"):
            for action in re.findall(r"uses: (\S+)", workflow.read_text(encoding="utf-8")):
                if not action.startswith("./"):
                    self.assertRegex(action, r"@[0-9a-f]{40}$", workflow.name)
        script = (root / "build-exe.ps1").read_text(encoding="utf-8")
        for line in script.splitlines():
            if "-m pip install" in line:
                self.assertIn("--require-hashes", line)


if __name__ == "__main__":
    unittest.main()
