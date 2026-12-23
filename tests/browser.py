"""A headless Chrome or Edge driven over the DevTools protocol with the standard library only."""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


# Chrome does not start on Windows with the redirected home folders of tests.isolation. It has its own profile anyway.
_ENV = dict(os.environ)


def find_browser() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        if path := shutil.which(name):
            return path
    for root in (_ENV.get(v) for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")):
        for exe in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            if root and (path := Path(root, exe)).is_file():
                return str(path)
    return None


class _WebSocket:
    """Client side of RFC 6455 for the text messages DevTools sends."""

    def __init__(self, url: str, timeout: float) -> None:
        host, _, path = url.removeprefix("ws://").partition("/")
        name, _, port = host.partition(":")
        self.sock = socket.create_connection((name, int(port)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        self.stream = self.sock.makefile("rb")
        status = self.stream.readline()
        if b" 101 " not in status:
            raise ConnectionError(f"DevTools refused the connection: {status!r}")
        while self.stream.readline() not in (b"\r\n", b""):
            pass

    def send(self, text: str) -> None:
        data = text.encode()
        size = len(data)
        head = bytes([0x81, 0x80 | size]) if size < 126 else (
            struct.pack(">BBH", 0x81, 0xFE, size) if size < 65536 else struct.pack(">BBQ", 0x81, 0xFF, size))
        # Clients must mask. A zero mask is valid and leaves the payload as it is.
        self.sock.sendall(head + bytes(4) + data)

    def receive(self) -> str:
        message = b""
        while True:
            first, size = self._read(2)
            if size == 126:
                size = struct.unpack(">H", self._read(2))[0]
            elif size == 127:
                size = struct.unpack(">Q", self._read(8))[0]
            data = self._read(size)
            opcode = first & 0x0F
            if opcode == 8:
                raise ConnectionError("The browser closed the page")
            if opcode in (0, 1):
                message += data
                if first & 0x80:
                    return message.decode()

    def _read(self, size: int) -> bytes:
        data = self.stream.read(size)
        if len(data) != size:
            raise ConnectionError("The browser closed the connection")
        return data

    def close(self) -> None:
        self.stream.close()
        self.sock.close()


class Page:
    """One tab. JavaScript exceptions, console errors and failed requests are collected in `errors`."""

    def __init__(self, url: str, *, timeout: float = 60.0) -> None:
        binary = find_browser()
        if binary is None:
            raise RuntimeError("Chrome or Edge is not installed")
        self.errors: list[str] = []
        self._id = 0
        self._profile = tempfile.TemporaryDirectory(prefix="ai_station_browser_", ignore_cleanup_errors=True)
        args = [binary, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self._profile.name}",
                "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-gpu",
                "--window-size=1400,1000"]
        if os.environ.get("CI"):
            # Hosted runners block the user namespaces that the sandbox needs. Only our own page is opened.
            args += ["--no-sandbox", "--disable-dev-shm-usage"]
        self._process = subprocess.Popen(args + ["about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         env=_ENV)
        self._socket: _WebSocket | None = None
        try:
            port = self._debug_port(timeout)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=timeout) as response:
                target = next(t for t in json.load(response) if t["type"] == "page")
            self._socket = _WebSocket(target["webSocketDebuggerUrl"], timeout)
            for domain in ("Runtime", "Log", "Page"):
                self.call(f"{domain}.enable")
            self.call("Page.navigate", url=url)
            self.wait("document.readyState === 'complete' && location.href !== 'about:blank'", timeout)
        except BaseException:
            self.close()
            raise

    def _debug_port(self, timeout: float) -> int:
        marker = Path(self._profile.name, "DevToolsActivePort")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self._process.poll() is None:
            try:
                lines = marker.read_text().split()
                if len(lines) >= 2:
                    return int(lines[0])
            except OSError:
                pass
            time.sleep(0.05)
        raise TimeoutError(f"The browser did not open its DevTools port (exit code {self._process.poll()})")

    def call(self, method: str, **params) -> dict:
        self._id += 1
        self._socket.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            message = json.loads(self._socket.receive())
            if message.get("id") == self._id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
            self._note_error(message.get("method"), message.get("params") or {})

    def _note_error(self, method: str | None, params: dict) -> None:
        if method == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            self.errors.append((details.get("exception") or {}).get("description") or details["text"])
        elif method == "Runtime.consoleAPICalled" and params["type"] == "error":
            self.errors.append(" ".join(str(a.get("value", a.get("description"))) for a in params["args"]))
        elif method == "Log.entryAdded" and params["entry"]["level"] == "error":
            self.errors.append(f"{params['entry']['text']} {params['entry'].get('url', '')}".strip())

    def run(self, script: str):
        """Evaluate JavaScript, wait for a promise, and return its JSON value."""
        result = self.call("Runtime.evaluate", expression=script, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            raise AssertionError((details.get("exception") or {}).get("description") or details["text"])
        return result["result"].get("value")

    def wait(self, condition: str, timeout: float = 30.0):
        """Poll until the expression is truthy and return its value."""
        deadline = time.monotonic() + timeout
        while True:
            value = self.run(condition)
            if value:
                return value
            if time.monotonic() > deadline:
                raise AssertionError(f"Timed out waiting for: {condition}\nPage errors: {self.errors}")
            time.sleep(0.05)

    def close(self) -> None:
        try:
            if self._socket is not None:
                self._socket.send(json.dumps({"id": 0, "method": "Browser.close"}))
                self._process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if self._socket is not None:
                self._socket.close()
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=10)
            self._profile.cleanup()
