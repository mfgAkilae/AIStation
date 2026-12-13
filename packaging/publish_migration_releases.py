#!/usr/bin/env python3
"""Publish AI Station transition releases to legacy mfgAkilae/QwenStation and mfgAkilae/InklingStation.

Why this exists:
- Existing Qwen Station v3.0.0 installs poll `mfgAkilae/QwenStation` for tags matching `v3+.*.*`
  with assets `Qwen-Station-Setup-<ver>.exe` (+ `.sha256`) and `Qwen-Station-<ver>-x86_64.AppImage` (+ `.sha256`).
- Publishing byte-identical AI Station installers under those asset names causes already-installed
  Qwen Station v3.0.0 apps to automatically offer AI Station as an upgrade and migrate seamlessly
  (and gives GitHub visitors on both legacy repos a direct 1-click upgrade to AI Station).

Usage:
    python3 packaging/publish_migration_releases.py --version 1.1.12 --assets-dir dist
    python3 packaging/publish_migration_releases.py --version 1.1.12 --assets-dir dist --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

QWEN_REPO = "mfgAkilae/QwenStation"
INKLING_REPO = "mfgAkilae/InklingStation"
AI_REPO = "mfgAkilae/AIStation"

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-[A-Za-z0-9.]+)?$")


def legacy_tag_for(ai_version: str, legacy: str) -> str:
    """Derive a strictly newer semver tag for a legacy repo from an AI Station version.

    - QwenStation v3.0.0 requires major >= 3 and tag > 3.0.0 -> map AI 1.M.P to 4.M.P (or 3+major.M.P).
    - InklingStation v0.11.0 -> map AI X.M.P directly to X.M.P (>= 1.0.0).
    """
    m = _SEMVER_RE.match((ai_version or "").strip())
    if not m:
        raise ValueError(f"Unsupported AI Station version: {ai_version!r}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if legacy == "qwen":
        return f"v{major + 3}.{minor}.{patch}"
    if legacy == "inkling":
        return f"v{max(1, major)}.{minor}.{patch}"
    raise ValueError(f"Unknown legacy target: {legacy!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256_sidecar(asset: Path) -> Path:
    digest = _sha256_file(asset)
    sidecar = asset.with_name(asset.name + ".sha256")
    sidecar.write_text(f"{digest}  {asset.name}\n", encoding="ascii", newline="\n")
    return sidecar


def stage_bridge_assets(
    ai_version: str,
    win_setup: Path | None,
    linux_appimage: Path | None,
    stage_dir: Path,
    legacy: str,
) -> tuple[str, list[Path]]:
    """Create legacy-named copies + fresh SHA-256 sidecars pointing to the AI Station installers."""
    tag = legacy_tag_for(ai_version, legacy)
    ver = tag.lstrip("v")
    prefix = "Qwen-Station" if legacy == "qwen" else "Inkling-Station"
    out_dir = stage_dir / legacy
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []

    if win_setup is not None and win_setup.is_file():
        legacy_win = out_dir / f"{prefix}-Setup-{ver}.exe"
        shutil.copy2(win_setup, legacy_win)
        files.extend([legacy_win, _write_sha256_sidecar(legacy_win)])

        direct_win = out_dir / win_setup.name
        if direct_win.name != legacy_win.name:
            shutil.copy2(win_setup, direct_win)
            files.extend([direct_win, _write_sha256_sidecar(direct_win)])

    if linux_appimage is not None and linux_appimage.is_file():
        legacy_lin = out_dir / f"{prefix}-{ver}-x86_64.AppImage"
        shutil.copy2(linux_appimage, legacy_lin)
        files.extend([legacy_lin, _write_sha256_sidecar(legacy_lin)])

        direct_lin = out_dir / linux_appimage.name
        if direct_lin.name != legacy_lin.name:
            shutil.copy2(linux_appimage, direct_lin)
            files.extend([direct_lin, _write_sha256_sidecar(direct_lin)])

    return tag, files


def release_notes(ai_version: str, legacy: str) -> tuple[str, str]:
    clean = ai_version.lstrip("v")
    name = "Qwen Station" if legacy == "qwen" else "Inkling Station"
    title = f"AI Station v{clean} — Upgrade from {name}"
    body = (
        f"{name} has evolved into AI Station v{clean} — your models, runtimes, settings, and coding agent configs "
        f"migrate automatically with zero re-downloads.\n\n"
        f"### What's included\n"
        f"- All **{name}** models, engines, settings, and coding agent integrations (T3 Code, OpenCode, Pi, DeepSeek Harness, VS Code Copilot).\n"
        f"- Unified support for Qwen4 35B A3B (Basalt, Strata AMD/NVIDIA, ISTA & GGUF), Qwen3.8 27B (q27), Inkling 2 Mini, Gemma 4, and local GGUFs.\n"
        f"- Automatic zero-copy reuse of your existing downloaded weights and runtimes.\n"
        f"- Full changelog and source: https://github.com/{AI_REPO}/releases/tag/v{clean}\n"
    )
    return title, body


def publish_target(repo: str, tag: str, title: str, body: str, files: list[Path], *, dry_run: bool = False) -> None:
    if not files:
        raise RuntimeError(f"No release assets found to publish to {repo} ({tag})")
    if dry_run:
        print(f"[DRY-RUN] {repo} {tag}: {title}")
        for f in files:
            print(f"  - {f.name} ({f.stat().st_size:,} bytes)")
        return
    view = subprocess.run(["gh", "release", "view", tag, "-R", repo], capture_output=True, text=True)
    if view.returncode == 0:
        subprocess.run(
            ["gh", "release", "edit", tag, "-R", repo, "--title", title, "--notes", body],
            check=True,
        )
        subprocess.run(
            ["gh", "release", "upload", tag, "-R", repo, "--clobber", *(str(f) for f in files)],
            check=True,
        )
    else:
        subprocess.run(
            [
                "gh", "release", "create", tag,
                "-R", repo,
                "--title", title,
                "--notes", body,
                *(str(f) for f in files),
            ],
            check=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish AI Station upgrade bridge releases to legacy Station repos.")
    parser.add_argument("--version", required=True, help="AI Station release version or tag (e.g. 1.1.12 or v1.1.12)")
    parser.add_argument("--assets-dir", required=True, help="Directory holding AI-Station-Setup-*.exe and/or *.AppImage")
    parser.add_argument("--targets", default="qwen,inkling", help="Comma-separated targets: qwen,inkling")
    parser.add_argument("--dry-run", action="store_true", help="Stage assets and verify checksums without calling gh")
    args = parser.parse_args(argv)

    clean_ver = args.version.lstrip("v")
    assets_dir = Path(args.assets_dir).resolve()
    win_setup = assets_dir / f"AI-Station-Setup-{clean_ver}.exe"
    linux_appimage = assets_dir / f"AI-Station-{clean_ver}-x86_64.AppImage"
    win_path = win_setup if win_setup.is_file() else next(iter(sorted(assets_dir.glob("AI-Station-Setup-*.exe"))), None)
    lin_path = linux_appimage if linux_appimage.is_file() else next(iter(sorted(assets_dir.glob("AI-Station-*-x86_64.AppImage"))), None)

    targets = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
    repo_map = {"qwen": QWEN_REPO, "inkling": INKLING_REPO}

    with tempfile.TemporaryDirectory(prefix="ais-bridge-release-") as tmp:
        stage_root = Path(tmp)
        for target in targets:
            if target not in repo_map:
                raise SystemExit(f"Unknown target: {target}")
            tag, files = stage_bridge_assets(clean_ver, win_path, lin_path, stage_root, target)
            title, body = release_notes(clean_ver, target)
            publish_target(repo_map[target], tag, title, body, files, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
