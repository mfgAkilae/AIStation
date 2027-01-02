"""GitHub Releases SHA-256 verified 1-click updater for AI Station (Windows & Linux).

Checks mfgAkilae/AIStation releases using only the Python standard library, verifies every download
against its matching `.sha256` release asset and the signed build provenance, and hands off execution to the updated `.exe` or
`.AppImage` after this process (and on Windows, its PyInstaller bootloader parent) exits.
"""

from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from . import __version__, installer, provenance
from .config import Config, data_dir

if TYPE_CHECKING:
    from .github_account import GitHubAccount

LOG = logging.getLogger("ai-station")

REPO = "mfgAkilae/AIStation"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases?per_page=100"
USER_AGENT = f"AIStation/{__version__}"
_CHUNK_BYTES = 256 * 1024
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([A-Za-z0-9]+)\.(\d+))?$")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
_ALLOWED_HOSTS = {
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

_CHECK_INTERVAL_SECONDS = 6 * 3600.0
_RETRY_FAILED_CHECK_BASE = 180.0
_RETRY_FAILED_CHECK_MAX = 900.0
_DOWNLOAD_ATTEMPTS = 3

_PYI_ENV_KEYS = frozenset({
    "_MEIPASS",
    "_MEIPASS2",
    "_PYI_APPLICATION_HOME_DIR",
    "_PYI_ARCHIVE_FILE",
    "_PYI_PARENT_PROCESS_LEVEL",
    "_PYI_SPLASH_IPC",
    "TCL_LIBRARY",
    "TK_LIBRARY",
})
_HANDOFF_ENV_KEYS = frozenset({
    "AIS_OLD_PID",
    "AIS_OLD_PPID",
    "AIS_NEW_EXE",
    "AIS_NEW_APP",
    "AIS_PORTABLE_EXE",
    "AIS_INSTALLED_EXE",
    "AIS_INSTALL_MODE",
    "AIS_HANDOFF_SCRIPT",
    "AIS_ARGS_JSON",
    "AIS_STATION_PORT",
    "AIS_HANDOFF_LOG",
    "AIS_UPDATED_FROM",
    "AIS_MIGRATE_FROM",
    "AIS_MIGRATE_CONFIG",
})
_INNO_SIGNATURES: tuple[bytes, ...] = (
    b"Inno Setup Setup Data (",
    b"Inno Setup Messages (",
)


def is_inno_setup_installer(path: Path) -> bool:
    """Return True if path contains a standard Inno Setup installer header signature."""
    try:
        overlap = max(len(sig) for sig in _INNO_SIGNATURES)
        tail = b""
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_BYTES):
                buf = tail + chunk
                if any(sig in buf for sig in _INNO_SIGNATURES):
                    return True
                tail = buf[-overlap:]
    except OSError:
        return False
    return False


def parse_version(text: str) -> tuple[int, int, int, int, int] | None:
    """Parse 1.0.0 or 1.0.0-rc.1 into a sortable tuple where final > prerelease."""
    m = _VERSION_RE.match((text or "").strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m.group(4) is not None:
        return (major, minor, patch, 0, int(m.group(5)))
    return (major, minor, patch, 1, 0)


def is_newer(candidate: str, current: str = __version__) -> bool:
    cand = parse_version(candidate)
    cur = parse_version(current)
    if cand is None or cur is None:
        return False
    return cand > cur


def _validate_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    if host not in _ALLOWED_HOSTS and not host.endswith(".githubusercontent.com"):
        raise ValueError(f"Refusing untrusted update host: {host}")
    return url


def parse_sha256_file(text: str, filename: str = "") -> str:
    fallback = ""
    base = Path(filename).name.lower() if filename else ""
    for line in (text or "").splitlines():
        m = _SHA256_RE.search(line)
        if not m:
            continue
        digest = m.group(1).lower()
        if not fallback:
            fallback = digest
        if base and base in line.lower():
            return digest
    return fallback


def expected_asset_name(version: str, platform_name: str | None = None) -> str:
    plat = platform_name or ("windows" if os.name == "nt" else "linux")
    clean = version.lstrip("v")
    if plat == "windows":
        return f"AI-Station-Setup-{clean}.exe"
    return f"AI-Station-{clean}-x86_64.AppImage"


def provenance_asset_name(version: str) -> str:
    return f"AI-Station-{version.lstrip('v')}.sigstore.json"


def default_channel(version: str = __version__) -> str:
    """Whoever installed a beta keeps getting betas until they choose otherwise."""
    parsed = parse_version(version)
    return "beta" if parsed is not None and parsed[3] == 0 else "stable"


def _first_summary_line(body: str) -> str:
    for raw in (body or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"[*_`]+", "", line).strip("- ").strip()
        if line:
            return line[:160]
    return ""


def pick_release(
    releases: list[dict],
    current_version: str = __version__,
    platform_name: str | None = None,
    channel: str = "",
) -> dict | None:
    """The newest complete release for this platform. The beta channel also offers stable releases."""
    plat = platform_name or ("windows" if os.name == "nt" else "linux")
    allow_prerelease = (channel or default_channel(current_version)) == "beta"
    best: tuple[tuple[int, int, int, int, int], dict] | None = None
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        if rel.get("prerelease") and not allow_prerelease:
            continue
        tag = str(rel.get("tag_name") or "").strip()
        parsed = parse_version(tag)
        if parsed is None or not is_newer(tag, current_version):
            continue
        if parsed[3] == 0 and not allow_prerelease:
            continue
        version = tag.lstrip("v")
        wanted = expected_asset_name(version, plat)
        wanted_sha = wanted + ".sha256"
        assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
        binary = assets.get(wanted)
        sha = assets.get(wanted_sha)
        proof = assets.get(provenance_asset_name(version))
        if not binary or not sha or not proof:
            continue
        asset_url = str(binary.get("browser_download_url") or "")
        sha_url = str(sha.get("browser_download_url") or "")
        proof_url = str(proof.get("browser_download_url") or "")
        try:
            _validate_url(asset_url)
            _validate_url(sha_url)
            _validate_url(proof_url)
        except ValueError:
            continue
        info = {
            "version": version,
            "tag": tag,
            "title": str(rel.get("name") or tag).strip(),
            "url": str(rel.get("html_url") or f"https://github.com/{REPO}/releases/tag/{tag}"),
            "published_at": str(rel.get("published_at") or ""),
            "asset_name": wanted,
            "asset_url": asset_url,
            "asset_size": int(binary.get("size") or 0),
            "sha256_url": sha_url,
            "provenance_url": proof_url,
            "summary": _first_summary_line(str(rel.get("body") or "")),
        }
        if best is None or parsed > best[0]:
            best = (parsed, info)
    return best[1] if best is not None else None


def can_self_update() -> bool:
    if os.name == "nt":
        return bool(getattr(sys, "frozen", False))
    return installer.installed_app_root() is not None


def updates_dir() -> Path:
    path = data_dir() / "updates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_old_updates(folder: Path | None = None) -> None:
    root = folder or (data_dir() / "updates")
    try:
        running = Path(sys.executable).resolve()
    except OSError:
        running = None
    if root.is_dir():
        for item in root.iterdir():
            if not item.is_file():
                continue
            try:
                if running is not None and item.resolve() == running:
                    continue
                item.unlink(missing_ok=True)
            except OSError:
                continue
    # Also remove any orphaned handoff scripts left behind in the parent data dir.
    parent = root.parent if folder is not None else data_dir()
    if parent.is_dir():
        for script in parent.glob("update-handoff*.ps1"):
            try:
                script.unlink(missing_ok=True)
            except OSError:
                continue


def _http_open(url: str, headers: dict[str, str] | None = None, timeout: int = 30):
    _validate_url(url)
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    authorization = hdrs.pop("Authorization", "")
    req = urllib.request.Request(url, headers=hdrs)
    if authorization:
        if urllib.parse.urlsplit(url).hostname != "api.github.com":
            raise ValueError("Refusing to send GitHub credentials to another host")
        # Unredirected: urllib would otherwise forward the token to whatever host a redirect names.
        req.add_unredirected_header("Authorization", authorization)
    resp = urllib.request.urlopen(req, timeout=timeout)
    try:
        final_url = resp.geturl()
        if final_url:
            _validate_url(final_url)
    except Exception:
        resp.close()
        raise
    return resp


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_with_retry(src: Path, dst: Path, attempts: int = 20, delay: float = 0.25) -> None:
    last_exc: OSError | None = None
    for idx in range(max(1, attempts)):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_exc = exc
            if idx + 1 >= attempts:
                break
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def _powershell_exe() -> str:
    found = shutil.which("powershell.exe")
    if found:
        return found
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    cand = os.path.join(sysroot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return cand if os.path.isfile(cand) else "powershell.exe"


def _win_process_image_path(pid: int) -> str | None:
    if os.name != "nt" or pid <= 0:
        return None
    try:
        import ctypes.wintypes as wt

        process_query_limited = 0x1000
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.OpenProcess.restype = wt.HANDLE
        k32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
        k32.QueryFullProcessImageNameW.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        handle = k32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return None
        try:
            size = wt.DWORD(32768)
            buf = ctypes.create_unicode_buffer(size.value)
            if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return None
            return buf.value
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return None


def parent_bootloader_pid() -> int | None:
    """Return the PyInstaller --onefile parent bootloader PID on Windows if it wraps this process."""
    if os.name != "nt" or not getattr(sys, "frozen", False) or not getattr(sys, "_MEIPASS", None):
        return None
    ppid = os.getppid()
    if ppid <= 0 or ppid == os.getpid():
        return None
    parent_img = _win_process_image_path(ppid)
    if not parent_img:
        return None
    try:
        same = os.path.normcase(os.path.realpath(parent_img)) == os.path.normcase(os.path.realpath(sys.executable))
    except OSError:
        same = False
    return ppid if same else None


def clean_handoff_env(base_env: dict[str, str] | None = None, *, is_windows: bool | None = None) -> dict[str, str]:
    """Build a child environment stripped of PyInstaller / AppImage / stale handoff variables.

    PyInstaller 6.x sets _PYI_APPLICATION_HOME_DIR, _PYI_ARCHIVE_FILE, and _PYI_PARENT_PROCESS_LEVEL
    in the unpacked child process. If inherited across an in-place exe replacement, the restarted
    PyInstaller bootloader tries to load python from the deleted _MEI* folder and crashes.
    """
    win = (os.name == "nt") if is_windows is None else is_windows
    raw = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    image_vars = set(installer.IMAGE_VARIABLES)
    for k, v in raw.items():
        ku = k.upper() if win else k
        if (
            k in _PYI_ENV_KEYS
            or ku in _PYI_ENV_KEYS
            or k in _HANDOFF_ENV_KEYS
            or ku in _HANDOFF_ENV_KEYS
            or ku.startswith("_PYI_")
            or ku.startswith("_MEIPASS")
            or ku.startswith("PYINSTALLER_")
        ):
            continue
        if not win and k in image_vars:
            continue
        cleaned[k] = v

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        try:
            mei_norm = os.path.normcase(os.path.normpath(str(meipass)))
        except OSError:
            mei_norm = str(meipass)
        for path_key in list(cleaned.keys()):
            if (path_key.upper() == "PATH") if win else (path_key == "PATH"):
                parts = cleaned[path_key].split(os.pathsep)
                kept = [
                    p for p in parts
                    if p and os.path.normcase(os.path.normpath(p)) != mei_norm
                ]
                cleaned[path_key] = os.pathsep.join(kept)
    return cleaned


_WIN_HANDOFF_PS = r"""
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Continue'
$oldPid = 0
if ($env:AIS_OLD_PID) { [void][int]::TryParse($env:AIS_OLD_PID, [ref]$oldPid) }
$oldPpid = 0
if ($env:AIS_OLD_PPID) { [void][int]::TryParse($env:AIS_OLD_PPID, [ref]$oldPpid) }
$stationPort = 0
if ($env:AIS_STATION_PORT) { [void][int]::TryParse($env:AIS_STATION_PORT, [ref]$stationPort) }
$newExe = $env:AIS_NEW_EXE
$portable = $env:AIS_PORTABLE_EXE
$installTarget = $env:AIS_INSTALLED_EXE
$installMode = if ($env:AIS_INSTALL_MODE) { $env:AIS_INSTALL_MODE } else { 'replace' }
$scriptSelf = $env:AIS_HANDOFF_SCRIPT
$argsJson = $env:AIS_ARGS_JSON
$logPath = $env:AIS_HANDOFF_LOG
$updatedFrom = $env:AIS_UPDATED_FROM

function Write-Log([string]$msg) {
  if (-not $logPath) { return }
  try {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff') $msg"
    Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
  } catch {}
}

function Show-UpdateError([string]$message) {
  Write-Log "FATAL: $message"
  if ($logPath) { $message += "`n`nUpdate log: $logPath" }
  try {
    $shell = New-Object -ComObject WScript.Shell -ErrorAction Stop
    [void]$shell.Popup($message, 0, 'AI Station update failed', 16)
  } catch {
    Write-Log "Could not show update error: $($_.Exception.Message)"
  }
}

if ($logPath) {
  try {
    $logDir = Split-Path -Parent $logPath
    if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
      New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    }
    Set-Content -LiteralPath $logPath -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff') Handoff started (mode=$installMode, oldPid=$oldPid, oldPpid=$oldPpid, port=$stationPort, from=$updatedFrom)" -Encoding UTF8 -ErrorAction SilentlyContinue
  } catch {}
}

function Quote-WinArg([string]$s) {
  if ($null -eq $s -or $s.Length -eq 0) { return '""' }
  if ($s -notmatch '[\s"]') { return $s }
  $escaped = $s -replace '(\\*)"', '$1$1\"'
  $escaped = $escaped -replace '(\\+)$', '$1$1'
  return '"' + $escaped + '"'
}

function Test-LocalPortOpen([int]$port) {
  if ($port -le 0) { return $false }
  $client = $null
  try {
    $client = New-Object System.Net.Sockets.TcpClient
    $iar = $client.BeginConnect('127.0.0.1', $port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(200, $false)) {
      $client.EndConnect($iar)
      return $true
    }
    return $false
  } catch {
    return $false
  } finally {
    if ($client) { try { $client.Close() } catch {} }
  }
}

function Replace-ExeWithRetry([string]$src, [string]$dst) {
  $dstDir = Split-Path -Parent $dst
  if ($dstDir -and -not (Test-Path -LiteralPath $dstDir)) {
    [void][System.IO.Directory]::CreateDirectory($dstDir)
  }
  $backup = $dst + '.bak'
  $hasBackup = $false
  if (Test-Path -LiteralPath $dst -PathType Leaf) {
    try {
      Copy-Item -LiteralPath $dst -Destination $backup -Force -ErrorAction Stop
      $hasBackup = $true
    } catch {
      Write-Log "Could not back up $dst to ${backup}: $($_.Exception.Message)"
    }
  }
  $tmp = $dst + '.tmp'
  $lastErr = ''
  try {
    Copy-Item -LiteralPath $src -Destination $tmp -Force -ErrorAction Stop
  } catch {
    Write-Log "Failed to stage $tmp from ${src}: $($_.Exception.Message)"
    Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    if ($hasBackup -and (Test-Path -LiteralPath $dst -PathType Leaf)) {
      Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
    }
    return $false
  }
  for ($i = 0; $i -lt 60; $i++) {
    try {
      Move-Item -LiteralPath $tmp -Destination $dst -Force -ErrorAction Stop
      Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
      Write-Log "Replaced $dst (attempt $($i + 1))"
      return $true
    } catch {
      $lastErr = $_.Exception.Message
      Start-Sleep -Milliseconds 250
    }
  }
  Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
  if (-not (Test-Path -LiteralPath $dst -PathType Leaf) -and (Test-Path -LiteralPath $backup -PathType Leaf)) {
    try {
      Move-Item -LiteralPath $backup -Destination $dst -Force -ErrorAction Stop
      Write-Log "Restored $dst from $backup after failed replace"
    } catch {
      try {
        Copy-Item -LiteralPath $backup -Destination $dst -Force -ErrorAction Stop
        Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
        Write-Log "Restored $dst from $backup after failed replace"
      } catch {
        Write-Log "Failed to restore $dst from ${backup}: $($_.Exception.Message)"
      }
    }
  } elseif ($hasBackup) {
    Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
  }
  Write-Log "Failed to replace $dst after 60 attempts: $lastErr"
  return $false
}

function Restore-InnoBackup([string]$backupDir, [string]$destExe, [string]$internalDir, [bool]$hadExe, [bool]$hadInternal) {
  $destDir = Split-Path -Parent $destExe
  if ($destDir -and -not (Test-Path -LiteralPath $destDir)) {
    [void][System.IO.Directory]::CreateDirectory($destDir)
  }
  if ($hadExe) {
    $backupExe = Join-Path $backupDir (Split-Path -Leaf $destExe)
    if (Test-Path -LiteralPath $backupExe -PathType Leaf) {
      try {
        Move-Item -LiteralPath $backupExe -Destination $destExe -Force -ErrorAction Stop
      } catch {
        Copy-Item -LiteralPath $backupExe -Destination $destExe -Force -ErrorAction Stop
      }
    }
  }
  if ($hadInternal) {
    $backupInternal = Join-Path $backupDir '_internal'
    if (Test-Path -LiteralPath $backupInternal -PathType Container) {
      if (Test-Path -LiteralPath $internalDir) {
        Remove-Item -LiteralPath $internalDir -Recurse -Force -ErrorAction Stop
      }
      try {
        Move-Item -LiteralPath $backupInternal -Destination $internalDir -Force -ErrorAction Stop
      } catch {
        Copy-Item -LiteralPath $backupInternal -Destination $internalDir -Recurse -Force -ErrorAction Stop
      }
    }
  } elseif ($internalDir -and (Test-Path -LiteralPath $internalDir -PathType Container)) {
    Remove-Item -LiteralPath $internalDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}

$setupError = ''
try {
  $argList = @()
  if ($argsJson) {
    $parsed = $argsJson | ConvertFrom-Json
    if ($parsed -is [System.Array]) { $argList = @($parsed) } elseif ($parsed) { $argList = @([string]$parsed) }
  }

  $deadline = (Get-Date).AddSeconds(90)
  while ((Get-Date) -lt $deadline) {
    $childAlive = ($oldPid -gt 0) -and [bool](Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
    $parentAlive = ($oldPpid -gt 0 -and $oldPpid -ne $oldPid) -and [bool](Get-Process -Id $oldPpid -ErrorAction SilentlyContinue)
    if (-not $childAlive -and -not $parentAlive) { break }
    Start-Sleep -Milliseconds 250
  }
  Write-Log "Process wait finished"

  if ($stationPort -gt 0) {
    $portDeadline = (Get-Date).AddSeconds(15)
    while ((Get-Date) -lt $portDeadline) {
      if (-not (Test-LocalPortOpen $stationPort)) { break }
      Start-Sleep -Milliseconds 200
    }
    Write-Log "Port $stationPort wait finished"
  }

  Start-Sleep -Milliseconds 300

  $target = $newExe
  if ($installMode -eq 'inno') {
    $destExe = if ($portable) { $portable } elseif ($installTarget) { $installTarget } else { '' }
    $destDir = if ($destExe) { Split-Path -Parent $destExe } else { '' }
    $internalDir = if ($destDir) { Join-Path $destDir '_internal' } else { '' }
    $hadExe = [bool]($destExe -and (Test-Path -LiteralPath $destExe -PathType Leaf))
    $hadInternal = [bool]($internalDir -and (Test-Path -LiteralPath $internalDir -PathType Container))
    $backupDir = ''
    $backedUpExe = $false
    $backedUpInternal = $false
    if ($destDir -and ($hadExe -or $hadInternal)) {
      $destParent = Split-Path -Parent $destDir
      $destLeaf = Split-Path -Leaf $destDir
      $candidates = @()
      if ($destParent -and $destLeaf) {
        $candidates += (Join-Path $destParent ($destLeaf + '.update-bak'))
      }
      $candidates += (Join-Path $destDir '.update-bak')
      foreach ($cand in $candidates) {
        try {
          if (Test-Path -LiteralPath $cand) {
            Remove-Item -LiteralPath $cand -Recurse -Force -ErrorAction Stop
          }
          [void][System.IO.Directory]::CreateDirectory($cand)
          $backupDir = $cand
          break
        } catch {
          Write-Log "Could not prepare backup dir ${cand}: $($_.Exception.Message)"
        }
      }
      if (-not $backupDir) {
        $setupError = "Could not create update backup directory before running Inno Setup"
        $updatedFrom = ''
      } else {
        try {
          if ($hadExe) {
            $destExeName = Split-Path -Leaf $destExe
            Copy-Item -LiteralPath $destExe -Destination (Join-Path $backupDir $destExeName) -Force -ErrorAction Stop
            $backedUpExe = $true
          }
          if ($hadInternal) {
            Copy-Item -LiteralPath $internalDir -Destination (Join-Path $backupDir '_internal') -Recurse -Force -ErrorAction Stop
            $backedUpInternal = $true
          }
          Write-Log "Backed up existing installation to $backupDir (exe=$backedUpExe, internal=$backedUpInternal)"
        } catch {
          $setupError = "Could not back up existing installation before running Inno Setup: $($_.Exception.Message)"
          $updatedFrom = ''
          Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
          $backupDir = ''
          $backedUpExe = $false
          $backedUpInternal = $false
        }
      }
    }

    if (-not $setupError) {
      $setupArgs = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-')
      if ($destDir) {
        $setupArgs += ("/DIR=" + $destDir)
      }
      if ($portable) {
        $setupArgs += @('/NOICONS', '/AISPORTABLE=1')
      }
      $setupJoined = ($setupArgs | ForEach-Object { Quote-WinArg ([string]$_) }) -join ' '
      Write-Log "Running Inno Setup installer $newExe ($setupJoined)"
      try {
        $setupProc = Start-Process -FilePath $newExe -ArgumentList $setupJoined -Wait -PassThru -ErrorAction Stop
        $setupCode = if ($null -ne $setupProc) { $setupProc.ExitCode } else { -1 }
        Write-Log "Inno Setup finished (exit=$setupCode)"
        if ($setupCode -ne 0) {
          throw "Inno Setup installer exited with code $setupCode"
        }
      } catch {
        $setupError = $_.Exception.Message
        $updatedFrom = ''
      }
    }

    $missingExe = (-not $destExe) -or (-not (Test-Path -LiteralPath $destExe -PathType Leaf))
    $missingInternal = $hadInternal -and (-not (Test-Path -LiteralPath $internalDir -PathType Container))
    if (-not $setupError -and ($missingExe -or $missingInternal)) {
      if ($missingExe) {
        $setupError = "AI Station executable not found after Inno Setup: $destExe"
      } else {
        $setupError = "AI Station runtime directory (_internal) missing after Inno Setup: $internalDir"
      }
      $updatedFrom = ''
    }

    if ($setupError) {
      if ($backupDir -and ($backedUpExe -or $backedUpInternal)) {
        Write-Log "Inno Setup failed ($setupError); restoring previous installation from $backupDir"
        try {
          Restore-InnoBackup $backupDir $destExe $internalDir $backedUpExe $backedUpInternal
          $restoredExe = (-not $backedUpExe) -or (Test-Path -LiteralPath $destExe -PathType Leaf)
          $restoredInternal = (-not $backedUpInternal) -or (Test-Path -LiteralPath $internalDir -PathType Container)
          if ($restoredExe -and $restoredInternal) {
            Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
            Write-Log "Restored previous installation from $backupDir"
          } else {
            Write-Log "Incomplete rollback; preserving backup at $backupDir"
          }
        } catch {
          Write-Log "Rollback failed (preserving backup at $backupDir): $($_.Exception.Message)"
        }
      }
    } elseif ($backupDir -and (Test-Path -LiteralPath $backupDir)) {
      Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
      Write-Log "Removed update backup $backupDir"
    }

    if (-not $destExe -or -not (Test-Path -LiteralPath $destExe -PathType Leaf)) {
      throw "AI Station executable not found after Inno Setup: $destExe"
    }
    if ($hadInternal -and -not (Test-Path -LiteralPath $internalDir -PathType Container)) {
      throw "AI Station runtime directory (_internal) missing after Inno Setup: $internalDir"
    }
    $target = $destExe
  } elseif ($portable) {
    if (Replace-ExeWithRetry $newExe $portable) {
      $target = $portable
      Remove-Item -LiteralPath $newExe -Force -ErrorAction SilentlyContinue
    } else {
      $setupError = "Could not replace $portable (file remained locked)"
      $updatedFrom = ''
      if (Test-Path -LiteralPath $portable -PathType Leaf) {
        $target = $portable
      } else {
        throw "AI Station executable not found: $portable"
      }
    }
  } elseif ($installTarget) {
    if (Replace-ExeWithRetry $newExe $installTarget) {
      $target = $installTarget
    } else {
      $setupError = "Could not replace $installTarget (file remained locked)"
      $updatedFrom = ''
      if (Test-Path -LiteralPath $installTarget -PathType Leaf) {
        $target = $installTarget
      } else {
        throw "AI Station executable not found: $installTarget"
      }
    }
  }

  foreach ($varName in @('AIS_OLD_PID','AIS_OLD_PPID','AIS_NEW_EXE','AIS_PORTABLE_EXE','AIS_INSTALLED_EXE','AIS_INSTALL_MODE','AIS_HANDOFF_SCRIPT','AIS_ARGS_JSON','AIS_STATION_PORT','AIS_HANDOFF_LOG')) {
    Remove-Item -Path ("Env:" + $varName) -ErrorAction SilentlyContinue
  }
  Get-ChildItem Env: | Where-Object { $_.Name -like '_PYI_*' -or $_.Name -like '_MEIPASS*' -or $_.Name -like 'PYINSTALLER_*' } | ForEach-Object {
    Remove-Item -Path ("Env:" + $_.Name) -ErrorAction SilentlyContinue
  }
  if ($updatedFrom) {
    $env:AIS_UPDATED_FROM = $updatedFrom
  } else {
    Remove-Item -Path 'Env:AIS_UPDATED_FROM' -ErrorAction SilentlyContinue
  }

  $workDir = Split-Path -Parent $target
  Write-Log "Launching $target (cwd=$workDir, args=$($argList.Count))"
  if ($argList.Count -gt 0) {
    $joined = ($argList | ForEach-Object { Quote-WinArg ([string]$_) }) -join ' '
    $proc = Start-Process -FilePath $target -ArgumentList $joined -WorkingDirectory $workDir -PassThru -ErrorAction Stop
  } else {
    $proc = Start-Process -FilePath $target -WorkingDirectory $workDir -PassThru -ErrorAction Stop
  }
  Write-Log "Launched PID=$($proc.Id)"
  if ($setupError) {
    Show-UpdateError $setupError
    exit 1
  }
} catch {
  $message = $_.Exception.Message
  if ($setupError) { $message = "$setupError. Could not restart AI Station: $message" }
  Show-UpdateError $message
  exit 1
} finally {
  if ($scriptSelf) {
    Remove-Item -LiteralPath $scriptSelf -Force -ErrorAction SilentlyContinue
  }
}
"""

_LINUX_HANDOFF_SH = """
log() {
  if [ -n "$AIS_HANDOFF_LOG" ]; then
    printf '%s %s\\n' "$(date '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo '-')" "$1" >> "$AIS_HANDOFF_LOG" 2>/dev/null || true
  fi
}
if [ -n "$AIS_HANDOFF_LOG" ]; then
  mkdir -p "$(dirname "$AIS_HANDOFF_LOG")" 2>/dev/null || true
  : > "$AIS_HANDOFF_LOG" 2>/dev/null || true
  if [ -w "$AIS_HANDOFF_LOG" ]; then
    exec 2>> "$AIS_HANDOFF_LOG"
  fi
fi
log "Handoff started (old_pid=$AIS_OLD_PID, from=$AIS_UPDATED_FROM, new=$AIS_NEW_APP)"
i=0
while [ -n "$AIS_OLD_PID" ] && kill -0 "$AIS_OLD_PID" 2>/dev/null && [ "$i" -lt 450 ]; do
  sleep 0.2
  i=$((i + 1))
done
sleep 0.3
log "Launching $AIS_NEW_APP"
NEW_APP="$AIS_NEW_APP"
unset AIS_OLD_PID AIS_NEW_APP AIS_HANDOFF_LOG AIS_STATION_PORT
# Extract-and-run works on Ubuntu 24.04+ (no libfuse2 by default) and NixOS alike;
# linux_handover installs into ~/.local/share/ai-station/app.
export APPIMAGE_EXTRACT_AND_RUN=1
if [ -f /etc/NIXOS ] && [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then
  for wrap in appimage-run steam-run; do
    if command -v "$wrap" >/dev/null 2>&1; then
      exec "$wrap" "$NEW_APP" "$@" >/dev/null
    fi
  done
fi
exec "$NEW_APP" "$@" >/dev/null
rc=$?
log "exec failed with code $rc"
exit "$rc"
"""


def spawn_handoff(
    staged_path: Path,
    old_pid: int,
    relaunch_args: list[str] | None = None,
    portable_target: Path | None = None,
    *,
    install_target: Path | None = None,
    install_mode: str | None = None,
    old_parent_pid: int | None = None,
    station_port: int | None = None,
    old_version: str = __version__,
    handoff_log: Path | None = None,
) -> subprocess.Popen:
    args = list(relaunch_args or [])
    log_path = handoff_log or (data_dir() / "update-handoff.log")
    if os.name == "nt":
        mode = install_mode or ("inno" if is_inno_setup_installer(staged_path) else "replace")
        script_dir = log_path.parent
        script_dir.mkdir(parents=True, exist_ok=True)
        script_path = script_dir / f"update-handoff-{os.getpid()}.ps1"
        script_path.write_text(_WIN_HANDOFF_PS, encoding="utf-8", newline="\r\n")
        env = clean_handoff_env(is_windows=True)
        env.update({
            "AIS_OLD_PID": str(old_pid),
            "AIS_OLD_PPID": str(old_parent_pid) if old_parent_pid else "",
            "AIS_NEW_EXE": str(staged_path),
            "AIS_PORTABLE_EXE": str(portable_target) if portable_target else "",
            "AIS_INSTALLED_EXE": str(install_target) if (install_target and not portable_target) else "",
            "AIS_INSTALL_MODE": mode,
            "AIS_HANDOFF_SCRIPT": str(script_path),
            "AIS_ARGS_JSON": json.dumps(args) if args else "",
            "AIS_STATION_PORT": str(station_port) if station_port else "",
            "AIS_HANDOFF_LOG": str(log_path),
            "AIS_UPDATED_FROM": str(old_version or ""),
        })
        # IMPORTANT: Never combine DETACHED_PROCESS with powershell.exe 5.1!
        # PowerShell 5.1 exits 0 without executing scripts when DETACHED_PROCESS is set.
        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP keeps PowerShell completely hidden and alive across exit,
        # without needing -WindowStyle Hidden or -EncodedCommand.
        return subprocess.Popen(
            [
                _powershell_exe(),
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "RemoteSigned",
                "-File",
                str(script_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW | NEW_PROCESS_GROUP,
            close_fds=True,
            env=env,
        )

    staged_path.chmod(0o755)
    env = clean_handoff_env(is_windows=False)
    env.update({
        "AIS_OLD_PID": str(old_pid),
        "AIS_NEW_APP": str(staged_path),
        "AIS_STATION_PORT": str(station_port) if station_port else "",
        "AIS_HANDOFF_LOG": str(log_path),
        "AIS_UPDATED_FROM": str(old_version or ""),
    })
    if not os.path.exists("/dev/fuse") or not os.access("/dev/fuse", os.R_OK | os.W_OK):
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    return subprocess.Popen(
        ["/bin/sh", "-c", _LINUX_HANDOFF_SH, "ai-station-update", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
        env=env,
    )


def _rate_limit_error(exc: urllib.error.HTTPError, authenticated: bool) -> str:
    """User-facing message when an HTTP error is an exhausted GitHub rate limit, else ''."""
    if exc.code not in (403, 429) or not exc.headers or exc.headers.get("X-RateLimit-Remaining") != "0":
        return ""
    reset = str(exc.headers.get("X-RateLimit-Reset") or "")
    when = f"after {time.strftime('%H:%M', time.localtime(int(reset)))}" if reset.isdigit() else "later"
    hint = "" if authenticated else " Connect a GitHub account in Settings > App & Advanced for a higher limit."
    return f"GitHub API rate limit reached; try again {when}.{hint}"


def open_release_api(url: str, headers: dict[str, str], account: GitHubAccount | None = None):
    """Use the connected account for release metadata only, retrying rejected tokens anonymously."""
    token = account.token() if account else ""
    try:
        if token:
            try:
                return _http_open(url, {**headers, "Authorization": f"Bearer {token}"}, timeout=20)
            except urllib.error.HTTPError as exc:
                if exc.code != 401:
                    raise
                LOG.warning("GitHub rejected the stored token; checking for updates anonymously")
                account.mark_rejected(token)
                token = ""
        return _http_open(url, headers, timeout=20)
    except urllib.error.HTTPError as exc:
        if limited := _rate_limit_error(exc, bool(token)):
            raise RuntimeError(limited) from exc
        raise


class UpdateChecker:
    """Thread-safe release checker and verified 1-click self-updater."""

    def __init__(
        self,
        enabled: bool = True,
        *,
        config: Config | None = None,
        current_version: str = __version__,
        api_url: str = RELEASES_API,
        allow_self_update: bool | None = None,
        account: GitHubAccount | None = None,
    ) -> None:
        self.enabled = enabled
        self.account = account
        self.config = config
        self.current_version = current_version
        self.api_url = api_url
        self.allow_self_update = can_self_update() if allow_self_update is None else allow_self_update
        self._lock = threading.Lock()
        self.status: str = "idle"
        self.release: dict | None = None
        self.dismissed_version: str = ""
        self.progress: list[int] | None = None
        self.checked_at: float | None = None
        self.error: str = ""
        self._cancelled = False
        self._recheck_after_install = False
        self._channel_generation = 0
        self._etag: str = ""
        self._last_check_mono: float = 0.0
        self._last_success_mono: float = 0.0
        self._failed_checks: int = 0

    @property
    def channel(self) -> str:
        return (self.config.update_channel if self.config else "") or default_channel(self.current_version)

    def _forget_offer_locked(self) -> None:
        self._etag = ""
        self.release = None
        self.dismissed_version = ""

    def channel_changed(self) -> None:
        """Forget the offer of the previous channel and look again."""
        with self._lock:
            self._channel_generation += 1
            if self.status in ("downloading", "verifying", "restarting"):
                self._recheck_after_install = True
                return
            self._forget_offer_locked()
            self.error = ""
            if self.status != "checking":
                self.status = "idle"
        self.check_async()

    def is_busy(self) -> bool:
        with self._lock:
            return self.status in ("downloading", "verifying", "restarting")

    def dismiss(self) -> None:
        with self._lock:
            if self.release:
                self.dismissed_version = self.release["version"]
            if self.status == "error":
                self.status = "available" if self.release else "idle"
                self.error = ""

    def cancel(self) -> None:
        with self._lock:
            if self.status in ("downloading", "verifying"):
                self._cancelled = True

    def maybe_check_periodic(self) -> bool:
        """Periodically re-check GitHub Releases (or retry a failed startup check) without burning rate limits."""
        if not self.enabled or (self.config and self.config.mock):
            return False
        now = time.monotonic()
        with self._lock:
            if self.status in ("checking", "downloading", "verifying", "restarting"):
                return False
            if self._last_check_mono <= 0.0:
                return False
            if self._last_success_mono <= 0.0:
                interval = min(
                    _RETRY_FAILED_CHECK_MAX,
                    _RETRY_FAILED_CHECK_BASE * (2 ** max(0, min(self._failed_checks - 1, 3))),
                )
            else:
                interval = _CHECK_INTERVAL_SECONDS
            if (now - self._last_check_mono) < interval:
                return False
        return self.check_async(manual=False)

    def _begin_check(self, manual: bool) -> bool:
        with self._lock:
            if self.status in ("checking", "downloading", "verifying", "restarting"):
                return False
            self.status = "checking"
            if manual:
                self.error = ""
                self.dismissed_version = ""
            return True

    def check_async(self, manual: bool = False) -> bool:
        if not self.enabled and not manual:
            return False
        if not self._begin_check(manual):
            return False
        threading.Thread(target=self._run_check, kwargs={"manual": manual}, name="update-check", daemon=True).start()
        return True

    def check_sync(self, manual: bool = False) -> dict:
        if not self._begin_check(manual):
            return self.snapshot()
        return self._run_check(manual)

    def _run_check(self, manual: bool) -> dict:
        now_mono = time.monotonic()
        with self._lock:
            channel = self.channel
            generation = self._channel_generation
            etag = "" if manual else self._etag
        error = None
        try:
            if self.config and self.config.mock:
                rel = None
                new_etag = ""
                not_modified = False
            else:
                headers = {"Accept": "application/vnd.github+json"}
                if etag:
                    headers["If-None-Match"] = etag
                not_modified = False
                new_etag = etag
                rel = None
                try:
                    with open_release_api(self.api_url, headers, self.account) as resp:
                        new_etag = str(resp.headers.get("ETag") or etag)
                        payload = json.loads(resp.read().decode("utf-8", "replace"))
                    if not isinstance(payload, list):
                        raise ValueError("Unexpected GitHub releases response")
                    rel = pick_release(payload, current_version=self.current_version, channel=channel)
                except urllib.error.HTTPError as exc:
                    if exc.code == 304:
                        not_modified = True
                    else:
                        raise
        except Exception as exc:
            LOG.warning("Update check failed (manual=%s): %s", manual, exc)
            error = f"Could not check GitHub for updates: {exc}"

        with self._lock:
            switched = generation != self._channel_generation or channel != self.channel
            if switched:
                self._forget_offer_locked()
                self.status = "idle"
            else:
                self.checked_at = round(time.time(), 1)
                self._last_check_mono = now_mono
                if error is not None:
                    self._failed_checks += 1
                    if manual:
                        self.error = error
                        self.status = "error"
                    else:
                        self.status = "available" if self.release else "idle"
                else:
                    self._last_success_mono = now_mono
                    self._failed_checks = 0
                    self._etag = new_etag
                    self.error = ""
                    if not not_modified:
                        self.release = rel
                    self.status = "available" if self.release else "up_to_date"
        if switched:
            self.check_async(manual=manual)
        return self.snapshot()

    def start_install(self, on_ready: Callable[[Path], None]) -> dict:
        with self._lock:
            if self.status in ("checking", "downloading", "verifying", "restarting"):
                return {"ok": False, "error": "An update is already in progress."}
            if not self.release:
                return {"ok": False, "error": "No update available."}
            if not self.allow_self_update and not (self.config and self.config.mock):
                return {"ok": False, "error": "Self-update is only available in packaged releases. Download from GitHub."}
            rel = dict(self.release)
            self.status = "downloading"
            self.error = ""
            self.progress = [0, int(rel.get("asset_size") or 0)]
            self._cancelled = False
        threading.Thread(target=self._run_install, args=(rel, on_ready), name="update-install", daemon=True).start()
        return {"ok": True, "version": rel["version"]}

    def _check_cancelled(self) -> None:
        with self._lock:
            if self._cancelled:
                raise InterruptedError("Update cancelled")

    def _fetch_text_with_retry(self, url: str, timeout: int = 30) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
            self._check_cancelled()
            try:
                with _http_open(url, timeout=timeout) as resp:
                    return resp.read().decode("utf-8", "replace")
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_exc = exc
                if attempt >= _DOWNLOAD_ATTEMPTS:
                    break
                time.sleep(float(attempt))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch {url}")

    def _download_with_retry(self, url: str, part: Path, expected_size: int) -> None:
        last_exc: Exception | None = None
        for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
            self._check_cancelled()
            part.unlink(missing_ok=True)
            try:
                with _http_open(url, timeout=120) as resp, part.open("wb") as out:
                    cl_header = resp.headers.get("Content-Length")
                    cl_bytes = int(cl_header) if (cl_header and str(cl_header).isdigit()) else 0
                    total = cl_bytes or expected_size
                    done = 0
                    last = 0.0
                    while True:
                        self._check_cancelled()
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last >= 0.2 or (total and done >= total):
                            last = now
                            with self._lock:
                                self.progress = [done, max(total, done)]
                    if cl_bytes > 0 and done < cl_bytes:
                        raise http.client.IncompleteRead(b"", cl_bytes - done)
                return
            except InterruptedError:
                part.unlink(missing_ok=True)
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_exc = exc
                part.unlink(missing_ok=True)
                if attempt >= _DOWNLOAD_ATTEMPTS:
                    break
                LOG.warning("Update download attempt %d/%d failed: %s", attempt, _DOWNLOAD_ATTEMPTS, exc)
                time.sleep(float(attempt))
        if last_exc is not None:
            raise last_exc

    def _finish_unsuccessful_install(self, part: Path | None, error: str | None = None) -> None:
        if part is not None:
            try:
                part.unlink(missing_ok=True)
            except OSError as exc:
                LOG.warning("Could not remove partial update %s: %s", part, exc)
        with self._lock:
            recheck = self._recheck_after_install
            if recheck:
                # Drop the old channel's offer before another install can claim it.
                self._recheck_after_install = False
                self._forget_offer_locked()
            self.progress = None
            self.error = error or ""
            self.status = "error" if error is not None else ("available" if self.release else "idle")
        if recheck:
            self.check_async()

    def _run_install(self, rel: dict, on_ready: Callable[[Path], None]) -> None:
        part: Path | None = None
        try:
            LOG.info("Starting verified update to v%s (%s)", rel["version"], rel["asset_name"])
            sha_text = self._fetch_text_with_retry(rel["sha256_url"], timeout=30)
            expected_sha = parse_sha256_file(sha_text, rel["asset_name"])
            if not expected_sha:
                raise RuntimeError(f"Release checksum file {rel['asset_name']}.sha256 did not contain a valid SHA-256.")

            proof = self._fetch_text_with_retry(rel["provenance_url"], timeout=30)
            provenance.verify(proof, rel["tag"], rel["asset_name"], expected_sha)
            LOG.info("Release files of %s were built by its release workflow", rel["tag"])

            dest = updates_dir() / rel["asset_name"]
            if dest.is_file() and _sha256_file(dest) == expected_sha:
                size = dest.stat().st_size
                LOG.info("Reusing already verified staged update %s", dest)
                with self._lock:
                    self.progress = [size, size]
            else:
                part = dest.with_name(dest.name + ".part")
                self._download_with_retry(rel["asset_url"], part, int(rel.get("asset_size") or 0))
                self._check_cancelled()
                with self._lock:
                    self.status = "verifying"
                actual_sha = _sha256_file(part)
                if actual_sha != expected_sha:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 verification failed for {rel['asset_name']}: "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )
                _replace_with_retry(part, dest)
                part = None
                LOG.info("Verified update SHA-256 (%s...) -> %s", actual_sha[:12], dest)

            self._check_cancelled()
            with self._lock:
                self.status = "restarting"
            on_ready(dest)
        except InterruptedError:
            LOG.info("Update download cancelled by user.")
            self._finish_unsuccessful_install(part)
        except provenance.ProvenanceError as exc:
            LOG.error("Update refused: %s", exc)
            self._finish_unsuccessful_install(
                part, f"Update refused because its origin could not be confirmed: {exc}. Nothing was installed."
            )
        except Exception as exc:
            LOG.error("Auto-update failed: %s", exc)
            self._finish_unsuccessful_install(part, str(exc))

    def snapshot(self) -> dict:
        with self._lock:
            rel = dict(self.release) if self.release else None
            return {
                "current": self.current_version,
                "latest": rel["version"] if rel else self.current_version,
                "status": self.status,
                "state": self.status,
                "available": rel,
                "release_url": rel["url"] if rel else "",
                "download_url": rel["asset_url"] if rel else "",
                "dismissed": bool(rel and self.dismissed_version == rel["version"]),
                "can_self_update": self.allow_self_update,
                "progress": list(self.progress) if self.progress else None,
                "checked_at": self.checked_at,
                "error": self.error,
                "enabled": self.enabled,
                "channel": self.channel,
            }
