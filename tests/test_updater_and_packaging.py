"""Tests for the verified GitHub Releases updater and icon/packaging helpers."""

from __future__ import annotations

import unittest

import make_icon
from ai_station import updater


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

    def test_pick_release_requires_binary_and_sha256_and_https(self) -> None:
        releases = [
            {
                "tag_name": "v1.1.0",
                "name": "AI Station v1.1.0",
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
                ],
            }
        ]
        picked = updater.pick_release(releases, current_version="1.0.0", platform_name="windows")
        self.assertIsNotNone(picked)
        self.assertEqual(picked["version"], "1.1.0")
        # Linux asset missing -> None
        self.assertIsNone(updater.pick_release(releases, current_version="1.0.0", platform_name="linux"))
        # Untrusted host rejected
        bad = [dict(releases[0], assets=[
            dict(releases[0]["assets"][0], browser_download_url="https://evil.example/a.exe"),
            releases[0]["assets"][1],
        ])]
        self.assertIsNone(updater.pick_release(bad, current_version="1.0.0", platform_name="windows"))

    def test_icon_rendering(self) -> None:
        png = make_icon.render(64)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        ico = make_icon.render_ico()
        self.assertTrue(ico.startswith(b"\x00\x00\x01\x00"))

    def test_windows_handoff_script_quotes_args_keeps_backup_and_waits_for_exit(self) -> None:
        script = updater._WIN_HANDOFF_PS
        self.assertIn("Quote-WinArg", script)
        self.assertIn(".bak", script)
        self.assertIn("Get-Process -Id $oldPid", script)
        self.assertNotIn("Wait-Process -Id $oldPid -Timeout 25", script)


if __name__ == "__main__":
    unittest.main()
