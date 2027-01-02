"""Regression tests for interrupted updates and incomplete release metadata."""

import os
import shutil
import subprocess
import tempfile
import unittest
import urllib.error
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from ai_station import engine_releases, installer, updater
from ai_station.config import Config


class LinuxInstallRecoveryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ai-station-recovery-")))
        self.source = root / "appimage_extracted_fixture"
        self.source.mkdir()
        (self.source / installer.BUILD_FILE).write_text("2.7.0", encoding="utf-8")
        (self.source / installer.START_FILE).write_bytes(b"new launch script")
        (self.source / "ai-station.png").write_bytes(b"icon")
        self.app = root / "app"
        self.paths = {name: root / name for name in ("app", "launcher", "desktop", "icon")}
        stack.enter_context(mock.patch.object(installer, "linux_paths", return_value=self.paths))
        stack.enter_context(mock.patch.object(installer, "image_dir", return_value=self.source))

    def test_interrupted_swap_recovers_before_retrying_copy(self):
        backup = self.app.with_suffix(".bak")
        staging = self.app.with_suffix(".new")
        backup.mkdir()
        (backup / installer.START_FILE).write_bytes(b"previous launch script")
        staging.mkdir()
        (staging / "interrupted").touch()

        def fail_copy(source, destination, *, symlinks):
            self.assertEqual((self.app / installer.START_FILE).read_bytes(), b"previous launch script")
            self.assertFalse(staging.exists())
            destination.mkdir()
            raise OSError("no space during staging")

        with (
            mock.patch.object(installer.shutil, "copytree", side_effect=fail_copy),
            mock.patch.object(installer.os, "execve") as execute,
        ):
            self.assertEqual(installer.linux_handover(["--lan"]), "no space during staging")
        execute.assert_not_called()
        self.assertEqual((self.app / installer.START_FILE).read_bytes(), b"previous launch script")
        self.assertFalse(staging.exists())

        real_rename = Path.rename

        def check_publication(path, target):
            if path == staging:
                self.assertEqual((backup / installer.START_FILE).read_bytes(), b"previous launch script")
            return real_rename(path, target)

        with mock.patch.object(Path, "rename", check_publication):
            start = installer.install_linux_app(self.source)
        self.assertEqual(start.read_bytes(), b"new launch script")
        self.assertFalse(backup.exists())

    def test_launcher_has_a_fallback_between_directory_renames(self):
        source = self.source / installer.START_FILE
        source.write_bytes(b'#!/bin/sh\nprintf "%s" "$1"\n')
        source.chmod(0o755)
        installer.install_linux_app(self.source)
        self.app.rename(self.app.with_suffix(".bak"))
        launcher = self.paths["launcher"]
        self.assertIn(str(self.app.with_suffix(".bak") / installer.START_FILE), launcher.read_text(encoding="utf-8"))
        if os.name == "posix":
            result = subprocess.run([launcher, "old build"], check=True, capture_output=True, timeout=5)
            self.assertEqual(result.stdout, b"old build")

    def test_exec_failure_leaves_appimage_source_available(self):
        with (
            mock.patch("builtins.print"),
            mock.patch.object(installer.os, "access", return_value=True),
            mock.patch.object(installer.os, "execve", side_effect=OSError("cannot execute AppRun")) as execute,
        ):
            self.assertEqual(installer.linux_handover([]), "cannot execute AppRun")
        start = str(self.app / installer.START_FILE)
        execute.assert_called_once_with(start, [start], mock.ANY)
        self.assertTrue((self.source / installer.START_FILE).is_file())


class UpdateCheckRecoveryTests(unittest.TestCase):
    def test_periodic_304_after_switching_away_and_back_rechecks_without_etag(self):
        config = Config(update_channel="stable")
        checker = updater.UpdateChecker(config=config, current_version="2.7.0", allow_self_update=True)
        offer = {"version": "2.8.0", "url": "", "asset_url": ""}
        checker.release = offer
        checker.status = "available"
        checker._etag = '"stable-list"'
        checker._last_check_mono = checker._last_success_mono = 1.0
        requested = []
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.headers = {"ETag": '"stable-list"'}
        response.read.return_value = b"[]"

        def open_release_api(url, headers, account):
            requested.append(headers.get("If-None-Match"))
            if len(requested) == 1:
                for channel in ("beta", "stable"):
                    config.update_channel = channel
                    checker.channel_changed()
                raise urllib.error.HTTPError(url, 304, "Not Modified", {}, None)
            return response

        with (
            mock.patch.object(updater.time, "monotonic", return_value=2 + updater._CHECK_INTERVAL_SECONDS),
            mock.patch.object(updater.threading, "Thread") as thread,
            mock.patch.object(updater, "open_release_api", side_effect=open_release_api),
            mock.patch.object(updater, "pick_release", return_value=offer),
        ):
            self.assertTrue(checker.maybe_check_periodic())
            request = thread.call_args.kwargs
            request["target"](**request["kwargs"])
            self.assertEqual(thread.call_count, 2)
            self.assertEqual((checker.release, checker._etag), (None, ""))
            retry = thread.call_args.kwargs
            retry["target"](**retry["kwargs"])

        self.assertEqual(requested, ['"stable-list"', None])
        self.assertEqual(checker.snapshot()["available"], offer)

    def test_loop_release_skips_incomplete_newer_builds(self):
        platform, suffix = engine_releases.PLATFORM, engine_releases.SUFFIX

        def release(build, *, platform=platform, digest="sha256:" + "1" * 64, size=1):
            version = f"0.8.0-loop{build}"
            return {
                "tag_name": "runtime-basalt-" + version,
                "assets": [{
                    "name": f"basalt-{version}-{platform}-x64.{suffix}", "digest": digest, "size": size,
                }],
            }

        rows = [release(9), release(12, platform="other-os"), release(10), release(11, digest=None),
                release(13, size=0)]
        with mock.patch.object(engine_releases, "_json", return_value=rows):
            found = engine_releases.loop_release()
        self.assertEqual(found.version, "0.8.0-loop10")
        self.assertEqual(found.assets[0].name, f"basalt-0.8.0-loop10-{platform}-x64.{suffix}")


class WindowsUpdateRecoveryTests(unittest.TestCase):
    def test_failed_inno_setup_restarts_station_and_reports_error(self):
        powershell = shutil.which("powershell" if os.name == "nt" else "pwsh")
        if not powershell:
            self.skipTest("PowerShell is required to exercise the handoff script with mocked commands")

        prelude = r"""
function Start-Process {
  [CmdletBinding()]
  param([string]$FilePath, [string]$ArgumentList, [string]$WorkingDirectory, [switch]$Wait, [switch]$PassThru)
  if ($FilePath -eq $env:AIS_TEST_SETUP) {
    [Console]::WriteLine("setup=$Wait")
    return [PSCustomObject]@{ ExitCode = 5 }
  }
  [Console]::WriteLine("restarted=$FilePath args=$ArgumentList updatedFrom=$env:AIS_UPDATED_FROM")
  return [PSCustomObject]@{ Id = 123 }
}
function New-Object {
  [CmdletBinding()]
  param([string]$ComObject)
  if ($ComObject -ne 'WScript.Shell') { throw "Unexpected COM object: $ComObject" }
  $popup = [PSCustomObject]@{}
  $popup | Add-Member -MemberType ScriptMethod -Name Popup -Value {
    param($message, $timeout, $title, $style)
    [Console]::WriteLine("popup=$title - $message")
    return 0
  }
  return $popup
}
"""
        with tempfile.TemporaryDirectory(prefix="ai-station-inno-recovery-") as directory:
            root = Path(directory)
            script = root / "test-handoff.ps1"
            script.write_text(prelude + updater._WIN_HANDOFF_PS, encoding="utf-8")
            target = root / "AI Station.exe"
            target.touch()
            setup = root / "AI-Station-Setup.exe"
            for dest_var in ("AIS_INSTALLED_EXE", "AIS_PORTABLE_EXE"):
                with self.subTest(dest_var=dest_var):
                    environment = updater.clean_handoff_env(is_windows=True)
                    environment.update({
                        dest_var: str(target),
                        "AIS_TEST_SETUP": str(setup),
                        "AIS_NEW_EXE": str(setup),
                        "AIS_INSTALL_MODE": "inno",
                        "AIS_UPDATED_FROM": "2.7.0",
                        "AIS_ARGS_JSON": '["--lan","--model","with spaces"]',
                    })
                    result = subprocess.run(
                        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
                         "-File", str(script)],
                        env=environment, capture_output=True, text=True, timeout=10,
                        creationflags=updater.NO_WINDOW,
                    )
                    self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
                    self.assertEqual(result.stdout.splitlines(), [
                        "setup=True",
                        f'restarted={target} args=--lan --model "with spaces" updatedFrom=',
                        "popup=AI Station update failed - Inno Setup installer exited with code 5",
                    ], result.stderr)

    def test_failed_inno_setup_wiping_internal_restores_exe_and_internal_dir(self):
        powershell = shutil.which("powershell" if os.name == "nt" else "pwsh")
        if not powershell:
            self.skipTest("PowerShell is required to exercise the handoff script with mocked commands")

        prelude = r"""
function Start-Process {
  [CmdletBinding()]
  param([string]$FilePath, [string]$ArgumentList, [string]$WorkingDirectory, [switch]$Wait, [switch]$PassThru)
  if ($FilePath -eq $env:AIS_TEST_SETUP) {
    $destDir = $env:AIS_TEST_DESTDIR
    $internalDir = Join-Path $destDir '_internal'
    $destExe = Join-Path $destDir 'AI-Station.exe'
    # Simulate Inno Setup [InstallDelete] wiping _internal/ before extraction fails.
    if (Test-Path -LiteralPath $internalDir) {
      Remove-Item -LiteralPath $internalDir -Recurse -Force
    }
    if ($env:AIS_TEST_SCENARIO -eq 'nonzero_wipe') {
      # Also simulate corrupting/removing AI-Station.exe and leaving a partial _internal file.
      Remove-Item -LiteralPath $destExe -Force -ErrorAction SilentlyContinue
      [void][System.IO.Directory]::CreateDirectory($internalDir)
      Set-Content -LiteralPath (Join-Path $internalDir 'partial.tmp') -Value 'CORRUPT' -Encoding ASCII
      [Console]::WriteLine("setup=nonzero_wipe")
      return [PSCustomObject]@{ ExitCode = 5 }
    }
    if ($env:AIS_TEST_SCENARIO -eq 'zero_missing_internal') {
      [Console]::WriteLine("setup=zero_missing_internal")
      return [PSCustomObject]@{ ExitCode = 0 }
    }
    if ($env:AIS_TEST_SCENARIO -eq 'success') {
      [void][System.IO.Directory]::CreateDirectory($internalDir)
      [System.IO.File]::WriteAllText($destExe, 'NEW_EXE_BYTES')
      [System.IO.File]::WriteAllText((Join-Path $internalDir 'python312.dll'), 'NEW_PY_DLL')
      [Console]::WriteLine("setup=success")
      return [PSCustomObject]@{ ExitCode = 0 }
    }
    throw "Unknown scenario: $env:AIS_TEST_SCENARIO"
  }
  [Console]::WriteLine("restarted=$FilePath updatedFrom=$env:AIS_UPDATED_FROM")
  return [PSCustomObject]@{ Id = 321 }
}
function New-Object {
  [CmdletBinding()]
  param([string]$ComObject)
  if ($ComObject -ne 'WScript.Shell') { throw "Unexpected COM object: $ComObject" }
  $popup = [PSCustomObject]@{}
  $popup | Add-Member -MemberType ScriptMethod -Name Popup -Value {
    param($message, $timeout, $title, $style)
    [Console]::WriteLine("popup=$title - $message")
    return 0
  }
  return $popup
}
"""
        for scenario in ("nonzero_wipe", "zero_missing_internal", "success"):
            for dest_var in ("AIS_INSTALLED_EXE", "AIS_PORTABLE_EXE"):
                with self.subTest(scenario=scenario, dest_var=dest_var):
                    with tempfile.TemporaryDirectory(prefix="ai-station-inno-bak-") as directory:
                        root = Path(directory)
                        script = root / "test-handoff.ps1"
                        script.write_text(prelude + updater._WIN_HANDOFF_PS, encoding="utf-8")
                        install_dir = root / "AI Station"
                        internal_dir = install_dir / "_internal"
                        (internal_dir / "sub").mkdir(parents=True)
                        target = install_dir / "AI-Station.exe"
                        target.write_bytes(b"OLD_EXE_BYTES")
                        (internal_dir / "python312.dll").write_bytes(b"OLD_PY_DLL")
                        (internal_dir / "sub" / "mod.pyd").write_bytes(b"OLD_SUB_PYD")
                        backup_dir = root / "AI Station.update-bak"
                        setup = root / "AI-Station-Setup.exe"

                        environment = updater.clean_handoff_env(is_windows=True)
                        environment.update({
                            dest_var: str(target),
                            "AIS_TEST_SETUP": str(setup),
                            "AIS_TEST_DESTDIR": str(install_dir),
                            "AIS_TEST_SCENARIO": scenario,
                            "AIS_NEW_EXE": str(setup),
                            "AIS_INSTALL_MODE": "inno",
                            "AIS_UPDATED_FROM": "2.7.0",
                        })
                        result = subprocess.run(
                            [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
                             "-File", str(script)],
                            env=environment, capture_output=True, text=True, timeout=15,
                            creationflags=updater.NO_WINDOW,
                        )
                        lines = result.stdout.splitlines()
                        self.assertFalse(backup_dir.exists(), f"Backup dir was left behind: {backup_dir}")
                        self.assertFalse((install_dir / ".update-bak").exists())

                        if scenario == "success":
                            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
                            self.assertEqual(target.read_bytes(), b"NEW_EXE_BYTES")
                            self.assertEqual((internal_dir / "python312.dll").read_bytes(), b"NEW_PY_DLL")
                            self.assertEqual(lines, [
                                "setup=success",
                                f"restarted={target} updatedFrom=2.7.0",
                            ], result.stderr)
                        else:
                            self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
                            self.assertEqual(target.read_bytes(), b"OLD_EXE_BYTES")
                            self.assertEqual((internal_dir / "python312.dll").read_bytes(), b"OLD_PY_DLL")
                            self.assertEqual((internal_dir / "sub" / "mod.pyd").read_bytes(), b"OLD_SUB_PYD")
                            self.assertFalse((internal_dir / "partial.tmp").exists())
                            self.assertEqual(lines[0], f"setup={scenario}")
                            self.assertEqual(lines[1], f"restarted={target} updatedFrom=")
                            self.assertTrue(lines[2].startswith("popup=AI Station update failed - "), lines)
                            if scenario == "nonzero_wipe":
                                self.assertIn("exited with code 5", lines[2])
                            else:
                                self.assertIn("_internal", lines[2])

    def test_failed_replace_mode_reports_error_restores_bak_and_restarts_old_exe(self):
        powershell = shutil.which("powershell" if os.name == "nt" else "pwsh")
        if not powershell:
            self.skipTest("PowerShell is required to exercise the handoff script with mocked commands")

        prelude = r"""
function Start-Sleep {
  param([int]$Milliseconds = 0, [int]$Seconds = 0)
}
function Move-Item {
  [CmdletBinding()]
  param(
    [string]$LiteralPath,
    [string]$Destination,
    [switch]$Force,
    [string]$ErrorAction
  )
  if ($LiteralPath -like '*.tmp' -and $Destination -eq $env:AIS_TEST_TARGET) {
    if ($env:AIS_TEST_REPLACE_MODE -eq 'delete_then_fail' -and (Test-Path -LiteralPath $Destination)) {
      Remove-Item -LiteralPath $Destination -Force
    }
    throw "The process cannot access the file because it is being used by another process."
  }
  Microsoft.PowerShell.Management\Move-Item -LiteralPath $LiteralPath -Destination $Destination -Force:$Force -ErrorAction:$ErrorAction
}
function Start-Process {
  [CmdletBinding()]
  param([string]$FilePath, [string]$ArgumentList, [string]$WorkingDirectory, [switch]$Wait, [switch]$PassThru)
  [Console]::WriteLine("restarted=$FilePath updatedFrom=$env:AIS_UPDATED_FROM")
  return [PSCustomObject]@{ Id = 456 }
}
function New-Object {
  [CmdletBinding()]
  param([string]$ComObject)
  if ($ComObject -ne 'WScript.Shell') { throw "Unexpected COM object: $ComObject" }
  $popup = [PSCustomObject]@{}
  $popup | Add-Member -MemberType ScriptMethod -Name Popup -Value {
    param($message, $timeout, $title, $style)
    [Console]::WriteLine("popup=$title - $message")
    return 0
  }
  return $popup
}
"""
        for mode in ("locked", "delete_then_fail"):
            for dest_var in ("AIS_INSTALLED_EXE", "AIS_PORTABLE_EXE"):
                with self.subTest(mode=mode, dest_var=dest_var):
                    with tempfile.TemporaryDirectory(prefix="ai-station-replace-recovery-") as directory:
                        root = Path(directory)
                        script = root / "test-handoff.ps1"
                        script.write_text(prelude + updater._WIN_HANDOFF_PS, encoding="utf-8")
                        target = root / "Programs" / "AI-Station.exe"
                        target.parent.mkdir(parents=True)
                        target.write_bytes(b"OLD_EXE_BYTES")
                        staged = root / "updates" / "AI-Station-New.exe"
                        staged.parent.mkdir(parents=True)
                        staged.write_bytes(b"NEW_EXE_BYTES")

                        environment = updater.clean_handoff_env(is_windows=True)
                        environment.update({
                            dest_var: str(target),
                            "AIS_TEST_TARGET": str(target),
                            "AIS_TEST_REPLACE_MODE": mode,
                            "AIS_NEW_EXE": str(staged),
                            "AIS_INSTALL_MODE": "replace",
                            "AIS_UPDATED_FROM": "2.7.0",
                        })
                        result = subprocess.run(
                            [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
                             "-File", str(script)],
                            env=environment, capture_output=True, text=True, timeout=15,
                            creationflags=updater.NO_WINDOW,
                        )
                        self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
                        # Target restored (or intact) with original bytes, never running from updates\
                        self.assertTrue(target.is_file())
                        self.assertEqual(target.read_bytes(), b"OLD_EXE_BYTES")
                        self.assertTrue(staged.is_file())
                        self.assertFalse(Path(str(target) + ".bak").exists())
                        self.assertFalse(Path(str(target) + ".tmp").exists())
                        self.assertEqual(result.stdout.splitlines(), [
                            f"restarted={target} updatedFrom=",
                            f"popup=AI Station update failed - Could not replace {target} (file remained locked)",
                        ], result.stderr)
