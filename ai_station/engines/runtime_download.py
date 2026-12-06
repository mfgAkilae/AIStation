"""Safe SHA-256 verified downloads, non-destructive publish, archive extraction, and folder set-aside."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .. import __version__

USER_AGENT = f"AIStation/{__version__}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB
_TAR_DATA_FILTER = hasattr(tarfile, "data_filter")


class DownloadCancelled(InterruptedError):
    """Raised when the user cancels a download or verification."""


class TargetExists(RuntimeError):
    """A file already sits at the destination of a finished download; never overwritten."""


def file_sha256(path: Path, cancel_event: threading.Event | None = None, cancelled: Callable[[], bool] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if (cancel_event and cancel_event.is_set()) or (cancelled and cancelled()):
                raise DownloadCancelled("Cancelled")
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def publish_no_replace(part: Path, dest: Path) -> None:
    """Move a finished download into place without ever overwriting an existing user file."""
    in_the_way = TargetExists(f"{dest} already exists and will not be replaced.")
    try:
        if os.name == "nt":
            os.rename(part, dest)
        else:
            os.link(part, dest)
            os.unlink(part)
        return
    except FileExistsError:
        raise in_the_way from None
    except OSError:
        if os.name == "nt":
            raise
    if dest.exists():
        raise in_the_way
    os.rename(part, dest)


def set_aside(folder: Path) -> Path | None:
    """Move an existing incomplete folder aside under a `.old` suffix rather than deleting user files."""
    if not folder.exists() and not folder.is_symlink():
        return None
    if folder.is_dir() and not folder.is_symlink() and not any(folder.iterdir()):
        folder.rmdir()
        return None
    for number in range(1, 1000):
        kept = folder.with_name(folder.name + (".old" if number == 1 else f".old-{number}"))
        if not kept.exists() and not kept.is_symlink():
            os.rename(folder, kept)
            return kept
    raise RuntimeError(f"{folder} is in the way and could not be renamed")


def replace_dir_with_retry(
    staging: Path,
    target: Path,
    *,
    is_complete: Callable[[Path], bool] | None = None,
    retries: int = 8,
    delay: float = 0.2,
) -> Path | None:
    """Move an existing target aside non-destructively and rename `staging` into `target` with Defender-lock retries."""
    kept: Path | None = None
    for attempt in range(retries):
        try:
            if target.exists() or target.is_symlink():
                if is_complete and is_complete(target):
                    return kept
                kept = set_aside(target)
            staging.rename(target)
            return kept
        except OSError:
            if is_complete and is_complete(target):
                return kept
            if attempt == retries - 1:
                raise
            time.sleep(delay)
    return kept


def download_verified(
    url: str,
    archive: Path,
    expected_sha256: str,
    progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
) -> None:
    """Fetch a pinned runtime archive into a temporary directory and verify its SHA-256."""
    if cancelled and cancelled():
        raise DownloadCancelled("Cancelled")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as response, archive.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        if progress:
            progress(0, total)
        while chunk := response.read(CHUNK_SIZE):
            if cancelled and cancelled():
                raise DownloadCancelled("Cancelled")
            digest.update(chunk)
            out.write(chunk)
            if progress:
                progress(out.tell(), total)
    if expected_sha256 and digest.hexdigest() != expected_sha256.lower():
        archive.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {archive.name}")


def _stream_to_part(
    url: str,
    part: Path,
    existing: int,
    expected_bytes: int | None,
    progress: Callable[[str], None] | None,
    on_bytes: Callable[[int, int], None] | None,
    cancel_event: threading.Event | None,
    name: str,
    headers_extra: dict[str, str] | None = None,
) -> None:
    headers = {"User-Agent": USER_AGENT, **(headers_extra or {})}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=90) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
        content_len = resp.headers.get("Content-Length")
        total = (existing + int(content_len)) if content_len and content_len.isdigit() else (expected_bytes or 0)
        mode = "ab" if existing > 0 else "wb"
        written = existing
        t0 = time.monotonic()
        last_report = 0.0
        if on_bytes and total:
            on_bytes(written, total)
        with part.open(mode) as out:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise DownloadCancelled("Setup cancelled by user.")
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 0.4 or (total and written >= total):
                    last_report = now
                    if on_bytes and total:
                        on_bytes(written, total)
                    if progress:
                        elapsed = max(0.1, now - t0)
                        mbps = (written - existing) / elapsed / (1024 * 1024)
                        if total:
                            pct = written / total * 100
                            progress(f"Downloading {name}: {pct:5.1f}% ({written / 1e9:.2f}/{total / 1e9:.2f} GB · {mbps:.1f} MB/s)")
                        else:
                            progress(f"Downloading {name}: {written / 1e6:.1f} MB ({mbps:.1f} MB/s)")


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    label: str | None = None,
    reuse: bool = True,
    headers_extra: dict[str, str] | None = None,
) -> Path:
    """Resumable HTTP Range download with size + SHA-256 verification and non-destructive publish."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if reuse and dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        sha_ok = True
        if expected_sha256:
            if progress:
                progress(f"Verifying existing {label or dest.name} (SHA-256)")
            sha_ok = file_sha256(dest, cancel_event=cancel_event) == expected_sha256.lower()
        if sha_ok:
            size = dest.stat().st_size
            if on_bytes:
                on_bytes(size, size)
            if progress:
                progress(f"Already present: {dest.name} ({size / 1e9:.2f} GB)")
            return dest

    part = dest.with_name(dest.name + ".part")
    name = label or dest.name
    for attempt in (1, 2):
        existing = part.stat().st_size if part.is_file() else 0
        if expected_bytes is not None and existing > expected_bytes:
            part.unlink(missing_ok=True)
            existing = 0
        resumed = existing > 0
        nothing_left = False
        if not (resumed and existing == expected_bytes):
            try:
                _stream_to_part(
                    url, part, existing, expected_bytes, progress, on_bytes, cancel_event, name,
                    headers_extra=headers_extra,
                )
            except urllib.error.HTTPError as exc:
                if exc.code != 416 or not resumed:
                    raise
                exc.close()
                nothing_left = True
        again = resumed and attempt == 1

        size = part.stat().st_size if part.is_file() else 0
        if expected_bytes is not None and size != expected_bytes:
            raise RuntimeError(f"{dest.name}: size mismatch ({size} instead of {expected_bytes} bytes)")
        if expected_sha256:
            if progress:
                progress(f"Verifying {name} (SHA-256)")
            actual = file_sha256(part, cancel_event=cancel_event)
            if actual == expected_sha256.lower():
                break
            part.unlink(missing_ok=True)
            if again:
                if progress:
                    progress(f"{name}: partial download did not match checksum; downloading again")
                continue
            raise RuntimeError(
                f"{dest.name}: checksum mismatch (SHA-256 {actual[:16]}... instead of {expected_sha256[:16]}...). "
                "The partial file was removed; try again."
            )
        if nothing_left:
            part.unlink(missing_ok=True)
            if again:
                continue
            raise RuntimeError(f"{dest.name}: server refused to resume download")
        break
    publish_no_replace(part, dest)
    if on_bytes:
        final_size = dest.stat().st_size
        on_bytes(final_size, final_size)
    return dest


def _safe_tar_members(tf: tarfile.TarFile, target_dir: Path) -> list[tarfile.TarInfo]:
    root = os.path.realpath(target_dir)

    def inside(path: str) -> bool:
        return os.path.commonpath([root, os.path.realpath(path)]) == root

    safe = []
    for member in tf.getmembers():
        dest = os.path.join(root, member.name)
        if os.path.isabs(member.name) or not inside(dest):
            raise RuntimeError(f"{member.name}: archive entry points outside target folder")
        if member.issym() or member.islnk():
            base = root if member.islnk() else os.path.dirname(dest)
            if os.path.isabs(member.linkname) or not inside(os.path.join(base, member.linkname)):
                raise RuntimeError(f"{member.name}: archive link points outside target folder")
        elif not (member.isfile() or member.isdir()):
            continue
        member.mode &= 0o755
        safe.append(member)
    return safe


def extract_archive(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        root = target_dir.resolve()
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                parts = info.filename.replace("\\", "/").split("/")
                if info.filename.startswith(("/", "\\")) or ".." in parts:
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
                out = (target_dir / info.filename).resolve()
                if not out.is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
            zf.extractall(target_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            if _TAR_DATA_FILTER:
                tf.extractall(target_dir, filter="data")
            else:
                tf.extractall(target_dir, members=_safe_tar_members(tf, target_dir))
