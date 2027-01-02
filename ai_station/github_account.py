"""Optional GitHub account for higher API rate limits on release checks.

GitHub allows 60 anonymous API requests per hour and IP address, but 5,000 per hour with a token. The token
is kept in the OS credential store (Windows Credential Manager, or the Secret Service through `secret-tool`
on Linux), never in ai-station.json, the logs, or anything the dashboard API returns.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import urllib.error

from . import updater

LOG = logging.getLogger("ai-station")

USER_API = "https://api.github.com/user"
CREDENTIAL_TARGET = "AIStation/github"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9._-]{20,1000}")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168


class _FILETIME(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32),
        ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.c_void_p),
        ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


def _advapi32():
    lib = ctypes.WinDLL("advapi32", use_last_error=True)
    lib.CredReadW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
    ]
    lib.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), ctypes.c_uint32]
    lib.CredDeleteW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.CredFree.argtypes = [ctypes.c_void_p]
    lib.CredFree.restype = None
    return lib


def _secret_tool(action: str, *, label: str = "", secret: str | None = None) -> subprocess.CompletedProcess:
    exe = shutil.which("secret-tool")
    if not exe:
        raise OSError("No system keyring found (install libsecret-tools)")
    args = [exe, action, *(["--label", label] if label else []), "service", CREDENTIAL_TARGET]
    # The secret goes through stdin so it never shows up in the process list.
    return subprocess.run(
        args, input=secret or "", capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60, env=updater.clean_handoff_env(),
    )


def read_credential() -> str:
    """Return the stored secret, or '' when none is stored."""
    if os.name != "nt":
        if not shutil.which("secret-tool"):
            return ""
        res = _secret_tool("lookup")
        return res.stdout.strip() if res.returncode == 0 else ""
    lib = _advapi32()
    ptr = ctypes.POINTER(_CREDENTIALW)()
    if not lib.CredReadW(CREDENTIAL_TARGET, _CRED_TYPE_GENERIC, 0, ctypes.byref(ptr)):
        err = ctypes.get_last_error()
        if err == _ERROR_NOT_FOUND:
            return ""
        raise ctypes.WinError(err)
    try:
        cred = ptr.contents
        return ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-8")
    finally:
        lib.CredFree(ptr)


def write_credential(secret: str, login: str) -> None:
    if os.name != "nt":
        res = _secret_tool("store", label=f"AI Station GitHub account ({login})", secret=secret)
        if res.returncode != 0:
            raise OSError(f"System keyring refused the token: {res.stderr.strip()[:200]}")
        return
    blob = secret.encode("utf-8")
    buf = ctypes.create_string_buffer(blob, len(blob))
    cred = _CREDENTIALW(
        Type=_CRED_TYPE_GENERIC,
        TargetName=CREDENTIAL_TARGET,
        Comment="AI Station release checks",
        CredentialBlobSize=len(blob),
        CredentialBlob=ctypes.cast(buf, ctypes.c_void_p),
        Persist=_CRED_PERSIST_LOCAL_MACHINE,
        UserName=login,
    )
    if not _advapi32().CredWriteW(ctypes.byref(cred), 0):
        raise ctypes.WinError(ctypes.get_last_error())


def delete_credential() -> None:
    if os.name != "nt":
        if shutil.which("secret-tool"):
            _secret_tool("clear")
            # `clear` also exits non-zero when nothing matched, so check the outcome instead.
            if read_credential():
                raise OSError("System keyring did not remove the token")
        return
    if not _advapi32().CredDeleteW(CREDENTIAL_TARGET, _CRED_TYPE_GENERIC, 0):
        err = ctypes.get_last_error()
        if err != _ERROR_NOT_FOUND:
            raise ctypes.WinError(err)


def gh_cli_token() -> str:
    """Return the token of the GitHub CLI's active github.com login."""
    exe = shutil.which("gh")
    if not exe:
        raise ValueError("GitHub CLI (gh) is not installed.")
    try:
        res = subprocess.run(
            [exe, "auth", "token", "--hostname", "github.com"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
            creationflags=NO_WINDOW, env=updater.clean_handoff_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("GitHub CLI did not respond.") from exc
    token = res.stdout.strip()
    if res.returncode != 0 or not token:
        raise ValueError("GitHub CLI is not signed in. Run `gh auth login` first.")
    return token


def verify_token(token: str) -> tuple[str, int]:
    """Ask GitHub who the token belongs to. Returns (login, requests per hour)."""
    headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"}
    try:
        with updater._http_open(USER_API, headers, timeout=20) as resp:
            limit = str(resp.headers.get("X-RateLimit-Limit") or "")
            login = str(json.loads(resp.read().decode("utf-8", "replace")).get("login") or "")
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise ValueError("GitHub rejected this token. It may be mistyped, expired, or revoked.") from exc
        raise ValueError(f"GitHub could not verify this token (HTTP {exc.code}).") from exc
    except OSError as exc:
        raise ValueError(f"Could not reach GitHub to verify this token: {exc}") from exc
    if not login:
        raise ValueError("GitHub did not return an account for this token.")
    return login, int(limit) if limit.isdigit() else 0


class GitHubAccount:
    """Thread-safe holder for the connected GitHub account."""

    def __init__(self, *, persist: bool = True) -> None:
        self.persist = persist
        self._lock = threading.Lock()
        self._store_lock = threading.Lock()  # Serializes credential store access; a keyring may prompt.
        self._loaded = not persist
        self._token = ""
        self._login = ""
        self._limit = 0
        self._saved = False
        self._rejected = False
        self._gh_available = bool(shutil.which("gh"))

    def load(self) -> None:
        """Read the stored account once. May block on a locked keyring, so call it off the UI path."""
        with self._store_lock:
            if self._loaded:
                return
            self._loaded = True
            try:
                raw = read_credential()
                data = json.loads(raw) if raw else {}
                token, login = str(data.get("token") or ""), str(data.get("login") or "")
            except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired) as exc:
                LOG.warning("Could not read the GitHub account from the credential store (%s)", type(exc).__name__)
                return
            if TOKEN_PATTERN.fullmatch(token):
                with self._lock:
                    self._token, self._login, self._saved = token, login, True

    def token(self) -> str:
        """Token to send with API requests, or '' for anonymous requests."""
        self.load()
        with self._lock:
            return "" if self._rejected else self._token

    def mark_rejected(self, token: str) -> None:
        with self._lock:
            if token and token == self._token:
                self._rejected = True

    def connect(self, token: str) -> dict:
        """Verify a token with GitHub, then store it. Raises ValueError with a user-facing message."""
        token = (token or "").strip()
        if not TOKEN_PATTERN.fullmatch(token):
            raise ValueError("This does not look like a GitHub token.")
        login, limit = verify_token(token)
        with self._store_lock:
            self._loaded = True
            saved = False
            if self.persist:
                try:
                    write_credential(json.dumps({"login": login, "token": token}), login)
                    saved = True
                except (OSError, subprocess.TimeoutExpired) as exc:
                    LOG.warning("GitHub account is kept for this session only (%s)", type(exc).__name__)
            with self._lock:
                self._token, self._login, self._limit = token, login, limit
                self._saved, self._rejected = saved, False
        return self.snapshot()

    def disconnect(self) -> dict:
        with self._store_lock:
            if self.persist:
                try:
                    delete_credential()
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise ValueError("Could not remove the token from the system credential store.") from exc
            self._loaded = True
            with self._lock:
                self._token = self._login = ""
                self._limit = 0
                self._saved = self._rejected = False
        return self.snapshot()

    def snapshot(self) -> dict:
        """UI-safe status. Never contains the token."""
        with self._lock:
            return {
                "connected": bool(self._token),
                "login": self._login,
                "rate_limit": self._limit,
                "saved": self._saved,
                "rejected": self._rejected,
                "gh_available": self._gh_available,
            }
