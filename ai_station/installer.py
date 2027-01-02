"""Installs AI Station on Windows (%LOCALAPPDATA%\\Programs, shortcuts, uninstall entry)
and on Linux (AppImage self-install into ~/.local/share/ai-station/app with launcher and menu entry).

No admin or root rights are needed; everything lives in the user's profile.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__

APP_NAME = "AI Station"
EXE_NAME = "AI-Station.exe"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\AIStation"
INNO_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\AIStation_is1"
MIGRATING_SETUP_NAME = "AI-Station.setup-migrating.old"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
IS_WINDOWS = os.name == "nt"

START_FILE = "AppRun"
BUILD_FILE = "VERSION"
IMAGE_VARIABLES = ("APPDIR", "APPIMAGE", "ARGV0", "OWD")


def install_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "Programs" / APP_NAME


def installed_exe() -> Path:
    return install_dir() / EXE_NAME


def start_menu_link() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / f"{APP_NAME}.lnk"


def installed_version() -> str | None:
    if os.name != "nt":
        return None
    import winreg
    for key_path in (INNO_UNINSTALL_KEY, UNINSTALL_KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                return str(winreg.QueryValueEx(key, "DisplayVersion")[0])
        except OSError:
            continue
    return None


def is_onedir() -> bool:
    """True when running from a PyInstaller --onedir bundle (has sibling _internal directory)."""
    if not getattr(sys, "frozen", False):
        return False
    try:
        return (Path(sys.executable).resolve().parent / "_internal").is_dir()
    except OSError:
        return False


def is_inno_installed() -> bool:
    """True when the Windows installation is managed by Inno Setup."""
    if os.name != "nt":
        return False
    try:
        if getattr(sys, "frozen", False) and (Path(sys.executable).resolve().parent / "unins000.exe").is_file():
            return True
    except OSError:
        pass
    if (install_dir() / "unins000.exe").is_file():
        return True
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, INNO_UNINSTALL_KEY):
            return True
    except OSError:
        return False


def is_portable() -> bool:
    """A settings file next to the exe marks a portable or development copy: it is never self-installed."""
    return (Path(sys.executable).resolve().parent / "ai-station.json").is_file()


def is_installed() -> bool:
    """True when running from an installed Windows location (Inno Setup or %LOCALAPPDATA%\\Programs\\AI Station)."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return False
    try:
        exe = Path(sys.executable).resolve()
        if exe == installed_exe().resolve():
            return True
        if is_onedir() and (exe.parent / "unins000.exe").is_file():
            return True
        return False
    except OSError:
        return False


def install_needed() -> bool:
    """True for a legacy --onefile release exe started outside its install folder that is newer or not installed."""
    if os.name != "nt" or not getattr(sys, "frozen", False) or is_portable() or is_onedir():
        return False
    if Path(sys.executable).resolve() == installed_exe().resolve():
        return False
    return installed_version() != __version__ or not installed_exe().is_file()


def registration_needed() -> bool:
    """True when running from a legacy --onefile installed exe whose registry version lags behind."""
    if os.name != "nt" or not getattr(sys, "frozen", False) or is_portable() or is_inno_installed():
        return False
    if not is_installed():
        return False
    return installed_version() != __version__ or not start_menu_link().is_file()


def cleanup_migration_artifacts(folder: Path | None = None) -> None:
    """Remove leftover migration files (e.g. from upgrading a legacy v1.1.0 single-file install to Inno Setup)."""
    if os.name != "nt":
        return
    roots: list[Path] = []
    if folder is not None:
        roots.append(folder)
    else:
        roots.append(install_dir())
        if getattr(sys, "frozen", False):
            try:
                cur = Path(sys.executable).resolve().parent
                if cur not in roots:
                    roots.append(cur)
            except OSError:
                pass
    for root in roots:
        if not root.is_dir():
            continue
        for name in (MIGRATING_SETUP_NAME, "AI-Station.exe.tmp"):
            try:
                (root / name).unlink(missing_ok=True)
            except OSError:
                pass


_SHORTCUTS = r"""
$shell = New-Object -ComObject WScript.Shell
$links = @($env:AIS_START_LINK, (Join-Path ([Environment]::GetFolderPath('Desktop')) 'AI Station.lnk'))
foreach ($link in $links) {
  $dir = Split-Path -Parent $link
  if ($dir -and -not (Test-Path -LiteralPath $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
  }
  $shortcut = $shell.CreateShortcut($link)
  $shortcut.TargetPath = $env:AIS_TARGET
  $shortcut.WorkingDirectory = Split-Path $env:AIS_TARGET
  $shortcut.Description = 'Unified local AI station for Qwen4, Qwen3.8, Gemma 4, Inkling 2 Mini and local GGUFs'
  $shortcut.Save()
}
"""

_REMOVE_SHORTCUTS = r"""
Remove-Item -LiteralPath $env:AIS_START_LINK -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path ([Environment]::GetFolderPath('Desktop')) 'AI Station.lnk') -ErrorAction SilentlyContinue
exit 0
"""


def _powershell_exe() -> str:
    found = shutil.which("powershell.exe")
    if found:
        return found
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    cand = os.path.join(sysroot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return cand if os.path.isfile(cand) else "powershell.exe"


_PS_UTF8_PRELUDE = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);"


def _powershell(script: str, **env: str) -> None:
    full_script = f"{_PS_UTF8_PRELUDE}\n{script}"
    result = subprocess.run(
        [_powershell_exe(), "-NoProfile", "-NonInteractive", "-Command", full_script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, creationflags=NO_WINDOW,
        env={**os.environ, **env},
    )
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or f"PowerShell exit code {result.returncode}")


def _replace_with_retry(src: Path, dst: Path, attempts: int = 40, delay: float = 0.25) -> None:
    """Atomically replace dst with src, retrying transient Windows Defender / bootloader file locks."""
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


def register_app(target: Path | None = None) -> Path:
    """Create/refresh Windows shortcuts and Add/Remove Programs uninstall registry entry."""
    import winreg
    exe = target or installed_exe()
    _powershell(_SHORTCUTS, AIS_TARGET=str(exe), AIS_START_LINK=str(start_menu_link()))
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
        for name, value in (
            ("DisplayName", APP_NAME),
            ("DisplayVersion", __version__),
            ("Publisher", "mfgAkilae"),
            ("InstallLocation", str(exe.parent)),
            ("DisplayIcon", str(exe)),
            ("UninstallString", f'"{exe}" --uninstall'),
        ):
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
        size_kb = max(1, exe.stat().st_size // 1024) if exe.is_file() else 1
        winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, size_kb)
    return exe


def install_app() -> Path:
    """Copy the running Windows exe to the install folder and register shortcuts + uninstall entry."""
    target = installed_exe()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        try:
            shutil.copy2(target, target.with_suffix(".exe.bak"))
        except OSError:
            pass
    tmp = target.with_suffix(".exe.tmp")
    shutil.copy2(sys.executable, tmp)
    try:
        _replace_with_retry(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return register_app(target)


def linux_paths() -> dict[str, Path]:
    """Where the app lives on Linux: its files, CLI launcher, menu entry, and icon."""
    data = Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share"))
    return {
        "app": data / "ai-station" / "app",
        "launcher": Path.home() / ".local" / "bin" / "ai-station",
        "desktop": data / "applications" / "ai-station.desktop",
        "icon": data / "icons" / "hicolor" / "256x256" / "apps" / "ai-station.png",
    }


def desktop_entry(command: str) -> str:
    quoted = '"' + "".join("\\" + char if char in '"`$\\' else char for char in command) + '"'
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=AI Station\n"
        "Comment=Unified local AI station for Qwen4, Qwen3.8, Gemma 4, Inkling 2 Mini and local GGUFs\n"
        f"Exec={quoted}\n"
        "Icon=ai-station\n"
        "Terminal=false\n"
        "Categories=Development;Science;\n"
    )


def image_dir() -> Path | None:
    mounted = os.environ.get("APPDIR")
    if IS_WINDOWS or not mounted:
        return None
    root = Path(mounted).resolve()
    return root if root in Path(__file__).resolve().parents and (root / START_FILE).is_file() else None


def installed_app_root() -> Path | None:
    if IS_WINDOWS:
        return None
    root = image_dir()
    if root is not None:
        return root
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / START_FILE).is_file() and (parent / "python").is_dir():
            return parent
    return None


def is_packaged() -> bool:
    if getattr(sys, "frozen", False):
        return not is_portable()
    return installed_app_root() is not None


def _build_of(folder: Path) -> str | None:
    try:
        return (folder / BUILD_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def install_linux_app(source: Path) -> Path:
    paths = linux_paths()
    app = paths["app"]
    staging = app.with_name(app.name + ".new")
    backup = app.with_name(app.name + ".bak")
    if not app.exists() and backup.exists():
        # An interrupted swap may have left the previous app only at the backup path.
        backup.rename(app)
    shutil.rmtree(staging, ignore_errors=True)
    app.parent.mkdir(parents=True, exist_ok=True)
    moved_old = False
    try:
        shutil.copytree(source, staging, symlinks=True)
        if app.exists():
            shutil.rmtree(backup, ignore_errors=True)
            app.rename(backup)
            moved_old = True
        staging.rename(app)
    except Exception:
        if moved_old and backup.exists() and not app.exists():
            try:
                backup.rename(app)
            except OSError:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    else:
        if moved_old:
            shutil.rmtree(backup, ignore_errors=True)
    _register_linux_app(paths)
    return app / START_FILE


def _register_linux_app(paths: dict[str, Path], *, repair: bool = False) -> None:
    """Finish registration independently of the atomic application directory swap."""
    app = paths["app"]
    start = app / START_FILE
    quoted = "'" + str(start).replace("'", "'\\''") + "'"
    backup = app.with_name(app.name + ".bak") / START_FILE
    quoted_backup = "'" + str(backup).replace("'", "'\\''") + "'"
    # Unpacked AppRun is a POSIX shell script, so only steam-run can wrap it in an FHS runtime
    # on NixOS (appimage-run rejects plain shell scripts because it expects an AppImage archive).
    launcher_sh = (
        "#!/bin/sh\n"
        f"start={quoted}\n"
        f"if [ ! -e \"$start\" ] && [ -x {quoted_backup} ]; then start={quoted_backup}; fi\n"
        "# On NixOS without nix-ld (/lib64/ld-linux-x86-64.so.2), wrap unpacked FHS AppRun via steam-run.\n"
        "if [ -f /etc/NIXOS ] && [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then\n"
        "  if command -v steam-run >/dev/null 2>&1; then\n"
        "    exec steam-run \"$start\" \"$@\"\n"
        "  fi\n"
        "  printf '%s\\n' "
        "'AI Station on NixOS requires an FHS runtime: run via `nix run github:mfgAkilae/AIStation`, "
        "install `steam-run`, or enable `programs.nix-ld`.' >&2\n"
        "fi\n"
        "exec \"$start\" \"$@\"\n"
    )
    launcher, desktop, icon = paths["launcher"], paths["desktop"], paths["icon"]
    if not repair or not launcher.is_file() or not os.access(launcher, os.X_OK):
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_text(launcher_sh, encoding="utf-8", newline="\n")
        launcher.chmod(0o755)
    if not repair or not desktop.is_file():
        desktop.parent.mkdir(parents=True, exist_ok=True)
        desktop.write_text(desktop_entry(str(launcher)), encoding="utf-8", newline="\n")
    if not repair or not icon.is_file():
        icon.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(app / "ai-station.png", icon)


def linux_handover(arguments: list[str]) -> str | None:
    source = image_dir()
    if source is None:
        return None
    paths = linux_paths()
    start = paths["app"] / START_FILE
    try:
        if _build_of(start.parent) != _build_of(source) or not start.is_file():
            install_linux_app(source)
            print(
                f"{APP_NAME} {__version__} is installed. Start it from the menu or with: "
                f"{paths['launcher']}",
                flush=True,
            )
        else:
            try:
                _register_linux_app(paths, repair=True)
            except OSError as exc:
                # Broken menu integration must not block an already installed app.
                print(f"Could not repair {APP_NAME} registration: {exc}", file=sys.stderr)
        appimage_name = Path(os.environ.get("APPIMAGE") or "").name.lower()
        environment = {name: value for name, value in os.environ.items() if name not in IMAGE_VARIABLES}
        if not environment.get("AIS_MIGRATE_FROM"):
            if appimage_name.startswith("qwen-station"):
                environment["AIS_MIGRATE_FROM"] = "qwen-station"
            elif appimage_name.startswith("inkling-station"):
                environment["AIS_MIGRATE_FROM"] = "inkling-station"
        # The AppImage runtime owns its extract directory. Keep it intact if execve fails.
        os.execve(str(start), [str(start), *arguments], environment)
    except OSError as exc:
        return str(exc)
    return None


def uninstall_app() -> None:
    """Remove shortcuts, uninstall registry entry, and installed app executable. Engine binaries and models stay."""
    if not IS_WINDOWS:
        for name, path in linux_paths().items():
            if name == "app":
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        return
    import winreg
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except OSError:
        pass
    unins_candidates = [install_dir() / "unins000.exe"]
    if getattr(sys, "frozen", False):
        try:
            unins_candidates.insert(0, Path(sys.executable).resolve().parent / "unins000.exe")
        except OSError:
            pass
    for unins in unins_candidates:
        if unins.is_file():
            subprocess.Popen(
                [str(unins), "/SILENT", "/NORESTART"],
                cwd=os.environ.get("SystemRoot") or None,
                creationflags=NO_WINDOW | NEW_PROCESS_GROUP,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return
    _powershell(_REMOVE_SHORTCUTS, AIS_START_LINK=str(start_menu_link()))
    folder = install_dir()
    if folder.is_dir():
        subprocess.Popen(
            f'cmd.exe /c "ping -n 6 127.0.0.1 >nul & rmdir /s /q "{folder}""',
            cwd=os.environ.get("SystemRoot") or None,
            creationflags=NO_WINDOW | NEW_PROCESS_GROUP,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
