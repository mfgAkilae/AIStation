"""Tests for the optional GitHub account that raises the release check rate limit."""

from __future__ import annotations

import email.message
import hashlib
import io
import json
import os
import subprocess
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from ai_station import app, engine_releases, github_account, updater
from ai_station.config import Config
from tests.isolation import isolated_env

TOKEN = "github_pat_" + "a1B2" * 10


class _Response(io.BytesIO):
    def __init__(self, data: bytes, url: str, headers: dict | None = None) -> None:
        super().__init__(data)
        self._url = url
        self.headers = headers or {}

    def geturl(self) -> str:
        return self._url


def _http_error(url: str, code: int, headers: dict | None = None) -> urllib.error.HTTPError:
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(url, code, "error", msg, None)


def _fake_github(url, headers=None, timeout=30):
    """GitHub that knows TOKEN and limits anonymous callers."""
    auth = (headers or {}).get("Authorization")
    if auth not in (None, f"Bearer {TOKEN}"):
        raise _http_error(url, 401)
    if url == github_account.USER_API:
        return _Response(b'{"login": "octocat"}', url, {"X-RateLimit-Limit": "5000"})
    if not auth:
        raise _http_error(url, 403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1800000000"})
    return _Response(b"[]", url)


class GitHubAccountTests(unittest.TestCase):
    def test_account_lifts_the_anonymous_rate_limit(self) -> None:
        with isolated_env(), mock.patch.object(updater, "_http_open", side_effect=_fake_github):
            account = github_account.GitHubAccount(persist=False)
            checker = updater.UpdateChecker(account=account)
            snap = checker.check_sync(manual=True)
            self.assertEqual(snap["status"], "error")
            self.assertRegex(snap["error"], r"try again after \d\d:\d\d\..*Connect a GitHub account")

            connected = account.connect(f"  {TOKEN}\n")
            self.assertEqual((connected["login"], connected["rate_limit"]), ("octocat", 5000))
            self.assertEqual(checker.check_sync(manual=True)["status"], "up_to_date")

    def test_engine_checks_share_account_and_leave_strata_feed_anonymous(self) -> None:
        with isolated_env(), mock.patch.object(updater, "_http_open", side_effect=_fake_github):
            station = app.Station(Config(mock=True, scan_dirs=[]))
            account = station.engine_updates.account
            self.assertIs(account, station.github)
            with self.assertRaisesRegex(RuntimeError, "Connect a GitHub account"):
                engine_releases.basalt_release(account)
            account.connect(TOKEN)

        feed = b'{"control":{"packages":[]},"shape_engines":{"packages":[]}}'
        release = {"tag_name": "v0.2.31", "assets": [{
            "name": "strata-feed.json", "size": len(feed),
            "digest": "sha256:" + hashlib.sha256(feed).hexdigest(),
        }]}
        with mock.patch.object(updater, "_http_open", side_effect=[
            _Response(json.dumps(release).encode(), updater.RELEASES_API),
            _Response(feed, "https://github.com/Niko1221/Strata"),
        ]) as opened:
            with self.assertRaisesRegex(ValueError, "No Strata package"):
                engine_releases.strata_release({"platform_tag": "windows-x86_64"}, account)
        api, download = opened.call_args_list
        self.assertTrue(api.args[0].startswith("https://api.github.com/"))
        self.assertEqual(api.args[1]["Authorization"], f"Bearer {TOKEN}")
        self.assertNotIn("Authorization", download.args[1])

    def test_revoked_token_falls_back_to_anonymous_check(self) -> None:
        seen: list[str | None] = []

        def _revoked(url, headers=None, timeout=30):
            auth = (headers or {}).get("Authorization")
            seen.append(auth)
            if auth:
                raise _http_error(url, 401)
            return _Response(b"[]", url)

        with isolated_env():
            account = github_account.GitHubAccount(persist=False)
            with mock.patch.object(updater, "_http_open", side_effect=_fake_github):
                account.connect(TOKEN)
            checker = updater.UpdateChecker(account=account)
            with mock.patch.object(updater, "_http_open", side_effect=_revoked):
                self.assertEqual(checker.check_sync()["status"], "up_to_date")
                checker.check_sync()
            self.assertEqual(seen, [f"Bearer {TOKEN}", None, None])
            self.assertTrue(account.snapshot()["rejected"])

    def test_token_is_sent_only_to_the_api_host_and_never_redirected(self) -> None:
        with mock.patch.object(updater.urllib.request, "urlopen", return_value=_Response(b"", updater.RELEASES_API)) as opened:
            updater._http_open(updater.RELEASES_API, {"Authorization": f"Bearer {TOKEN}"})
            req = opened.call_args.args[0]
            self.assertEqual(req.get_header("Authorization"), f"Bearer {TOKEN}")
            self.assertNotIn("Authorization", req.headers)  # urllib copies only these to a redirect
            opened.reset_mock()
            with self.assertRaises(ValueError):
                updater._http_open("https://github.com/x", {"Authorization": f"Bearer {TOKEN}"})
            opened.assert_not_called()

    def test_invalid_tokens_are_not_stored(self) -> None:
        with (
            isolated_env(),
            mock.patch.object(updater, "_http_open", side_effect=_fake_github) as opened,
            mock.patch.object(github_account, "write_credential") as write,
        ):
            account = github_account.GitHubAccount()
            for bad in ("", "short", TOKEN + "\r\nX-Evil: 1"):
                with self.assertRaises(ValueError):
                    account.connect(bad)
            opened.assert_not_called()
            with self.assertRaisesRegex(ValueError, "rejected"):
                account.connect("x" * 40)
            write.assert_not_called()

    def test_without_a_keyring_the_account_lasts_for_the_session(self) -> None:
        with (
            isolated_env(),
            mock.patch.object(updater, "_http_open", side_effect=_fake_github),
            mock.patch.object(github_account, "write_credential", side_effect=OSError("no keyring")),
        ):
            account = github_account.GitHubAccount()
            self.assertFalse(account.connect(TOKEN)["saved"])
            self.assertEqual(account.token(), TOKEN)

    @unittest.skipUnless(os.name == "nt", "Windows Credential Manager")
    def test_windows_credential_manager_round_trip(self) -> None:
        with isolated_env(), mock.patch.object(updater, "_http_open", side_effect=_fake_github):
            try:
                self.assertTrue(github_account.GitHubAccount().connect(TOKEN)["saved"])
                restarted = github_account.GitHubAccount()
                self.assertEqual(restarted.token(), TOKEN)
                self.assertEqual(restarted.snapshot()["login"], "octocat")
                restarted.disconnect()
                self.assertEqual(github_account.read_credential(), "")
                self.assertEqual(github_account.GitHubAccount().token(), "")
                restarted.disconnect()  # Removing a missing credential is fine.
            finally:
                github_account.delete_credential()

    def test_secret_tool_receives_the_token_through_stdin(self) -> None:
        done = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with (
            mock.patch.object(github_account.os, "name", "posix"),
            mock.patch.object(github_account.shutil, "which", return_value="/usr/bin/secret-tool"),
            mock.patch.object(github_account.subprocess, "run", return_value=done) as run,
            mock.patch.object(updater, "clean_handoff_env", return_value={}),
        ):
            github_account.write_credential(TOKEN, "octocat")
        self.assertNotIn(TOKEN, " ".join(run.call_args.args[0]))
        self.assertEqual(run.call_args.kwargs["input"], TOKEN)
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(run.call_args.kwargs.get("errors"), "replace")

    def test_gh_cli_token_uses_utf8_encoding(self) -> None:
        done = subprocess.CompletedProcess([], 0, stdout=TOKEN + "\n", stderr="")
        with (
            mock.patch.object(github_account.shutil, "which", return_value="gh"),
            mock.patch.object(github_account.subprocess, "run", return_value=done) as run,
            mock.patch.object(updater, "clean_handoff_env", return_value={}),
        ):
            self.assertEqual(github_account.gh_cli_token(), TOKEN)
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(run.call_args.kwargs.get("errors"), "replace")

    def test_http_endpoints_never_return_the_token(self) -> None:
        with isolated_env(), mock.patch.object(updater, "_http_open", side_effect=_fake_github):
            station = app.Station(Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[]))
            httpd = app.make_http_server(station)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"

            def call(path: str, body: dict | None = None) -> tuple[int, str]:
                data = None if body is None else json.dumps(body).encode()
                req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, resp.read().decode()
                except urllib.error.HTTPError as exc:
                    return exc.code, exc.read().decode()

            try:
                code, text = call("/api/github/connect", {"token": TOKEN})
                self.assertEqual(code, 200, text)
                self.assertNotIn(TOKEN, text)
                _, state = call("/api/state")
                self.assertNotIn(TOKEN, state)
                self.assertEqual(json.loads(state)["github"]["login"], "octocat")
                self.assertEqual(call("/api/github/connect", {"token": "y" * 40})[0], 400)

                # Other machines neither see the account nor change it, even with a valid API key.
                station.config.api_key = "remote-key-123"
                with (
                    mock.patch.object(app, "_is_loopback_ip", return_value=False),
                    mock.patch.object(app, "_bearer_token", return_value="remote-key-123"),
                ):
                    opener = urllib.request.Request(base + "/api/state", headers={"Authorization": "Bearer remote-key-123"})
                    with urllib.request.urlopen(opener, timeout=5) as resp:
                        self.assertIsNone(json.loads(resp.read())["github"])
                    remote = urllib.request.Request(
                        base + "/api/github/disconnect", data=b"{}", headers={"Authorization": "Bearer remote-key-123"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(remote, timeout=5)
                    self.assertEqual(ctx.exception.code, 403)
                self.assertTrue(station.github.snapshot()["connected"])

                code, text = call("/api/github/disconnect", {})
                self.assertEqual((code, json.loads(text)["github"]["connected"]), (200, False))
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()


if __name__ == "__main__":
    unittest.main()
