"""Atomic selection of side-by-side engine installs. Original runtimes stay untouched.

Each channel keeps one selection.json:
  active, previous, auto   the selection from the engine updates page
  good      {family: name}    the install that last answered a model of this family
  bad       {family: [name]}  installs that failed while an older one worked
  rejected  {version, app, reason}  a release that did not pass the check before activation
  kept      [name]            old installs the user decided to keep
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..config import _atomic_write_json

_family: ContextVar[str] = ContextVar("engine_family", default="")
_trying: ContextVar[tuple[str, str]] = ContextVar("engine_trying", default=("", ""))
_without: ContextVar[tuple[str, str]] = ContextVar("engine_without", default=("", ""))
_LOCK = threading.RLock()
_LEFTOVER = re.compile(r"tmp[a-z0-9_]{8}")
LEFTOVER_AGE = 24 * 3600
STAGING_AGE = 3600  # A new install is checked before it is selected. Leave it alone meanwhile.
generation = 0  # Counts trial results, so the updates page knows when to look again.


def directory(prefix: Path, key: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]+", key):
        raise ValueError("Invalid runtime key")
    return prefix / "engine" / "updates" / key


def _load(prefix: Path, key: str) -> dict | None:
    """None means the state is missing or unreadable, which must never look like an empty selection."""
    try:
        state = json.loads((directory(prefix, key) / "selection.json").read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else None
    except (OSError, ValueError):
        return None


def read(prefix: Path, key: str) -> dict:
    return _load(prefix, key) or {}


def save(prefix: Path, key: str, state: dict) -> None:
    _atomic_write_json(directory(prefix, key) / "selection.json", state)


@contextmanager
def _guard(prefix: Path, key: str):
    """One writer per channel, also across a desktop app and a pool started from the command line."""
    folder = directory(prefix, key)
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(folder / ".lock", "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _load_for_update(prefix: Path, key: str) -> dict:
    """Read selection.json strictly for an in-place update: only missing files start empty."""
    path = directory(prefix, key) / "selection.json"
    for attempt in range(5):
        try:
            raw = path.read_text(encoding="utf-8")
            break
        except FileNotFoundError:
            return {}
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)
    state = json.loads(raw)
    if not isinstance(state, dict):
        raise ValueError(f"Corrupt runtime selection state in {path}: expected JSON object")
    return state


def update(prefix: Path, key: str, change) -> dict:
    """Apply change(state) to the current state, so parallel writers cannot undo each other."""
    with _guard(prefix, key):
        state = _load_for_update(prefix, key)
        change(state)
        save(prefix, key, state)
        return state


@contextmanager
def _scoped(var: ContextVar, value):
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def for_family(family: str):
    """Select installs for models of this family. Without it, a lookup returns the channel's selection."""
    return _scoped(_family, family or "")


def trying(key: str, name: str):
    """Select this install in its channel, as if it were already active."""
    return _scoped(_trying, (key, name))


def without(key: str, name: str):
    """Plan as if this install had failed."""
    return _scoped(_without, (key, name))


def _name_pattern(key: str) -> str:
    semver = r"[0-9]+\.[0-9]+\.[0-9]+"
    pattern = semver
    if key.startswith("strata-"):
        pattern = semver + "-" + semver
    elif key.startswith("llama-"):
        pattern = r"b[0-9]+"
    elif key == "basalt-loop":
        pattern += r"-loop[0-9]+"
    return pattern + r"-[0-9a-f]{12}"


def _table(state: dict, field: str) -> dict:
    value = state.get(field)
    return value if isinstance(value, dict) else {}


def _failed(state: dict, family: str) -> list:
    names = _table(state, "bad").get(family)
    return names if isinstance(names, list) else []


def selected(prefix: Path, key: str) -> Path | None:
    state = read(prefix, key)
    family = _family.get()
    names = [state.get("active")]
    if _trying.get()[0] == key:
        names = [_trying.get()[1]]
    else:
        failed = [*_failed(state, family), *([_without.get()[1]] if _without.get()[0] == key else [])]
        if names[0] in failed:
            names = [n for n in (_table(state, "good").get(family), state.get("previous")) if n not in failed]
    for name in names:
        if isinstance(name, str) and re.fullmatch(_name_pattern(key), name):
            path = directory(prefix, key) / name
            if path.is_dir():
                return path
    return None


def managed(root: Path) -> bool:
    return root.parent.parent.name == "updates" and root.parent.parent.parent.name == "engine"


def install_of(path: Path | str) -> tuple[Path, str, str] | None:
    """(storage folder, channel, install name) for a path inside a managed install."""
    path = Path(path)
    for root in (path, *path.parents):
        if len(root.parts) > 4 and managed(root):
            return root.parents[3], root.parent.name, root.name
    return None


def version(root: Path) -> str:
    """Managed directory names end in a unique installation ID."""
    return root.name.rsplit("-", 1)[0]


def llama_server(prefix: Path, backend: str) -> Path | None:
    if backend not in ("vulkan", "cuda", "nvfp4", "rocm"):
        return None
    root = selected(prefix, f"llama-{backend}")
    if root:
        exe = root / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if exe.is_file():
            return exe
    return None


# ---- Trial results ----

def answered(state: dict) -> set[str]:
    return {name for name in _table(state, "good").values() if isinstance(name, str)}


def mark_good(prefix: Path, key: str, name: str, family: str) -> None:
    global generation

    def change(state):
        state["good"] = {**_table(state, "good"), family: name}
        if name == state.get("active"):
            state["bad"] = {f: names for f, names in _table(state, "bad").items() if f != family}

    update(prefix, key, change)
    generation += 1


def mark_bad(prefix: Path, key: str, name: str, family: str) -> None:
    global generation

    def change(state):
        state["bad"] = {**_table(state, "bad"), family: sorted({*_failed(state, family), name})}
        state["good"] = {f: n for f, n in _table(state, "good").items() if (f, n) != (family, name)}

    update(prefix, key, change)
    generation += 1


def held_back(prefix: Path, key: str) -> list[str]:
    """Families that do not use the active install because it failed for them."""
    state = read(prefix, key)
    return sorted(f for f in _table(state, "bad") if state.get("active") in _failed(state, f))


# ---- Old installs ----

def _own_folder(path: Path) -> bool:
    """A real folder directly in its channel, not a link to somewhere else."""
    try:
        return path.is_dir() and not path.is_symlink() and path.resolve().parent == path.parent.resolve()
    except OSError:
        return False


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return 0.0


def surplus(prefix: Path, key: str, keep: tuple[Path, ...] = ()) -> list[Path]:
    """Installs nothing refers to any more, plus the remains of downloads that never finished.

    Installs count only after the active one has answered a model. Before that, nobody knows which old one works.
    """
    folder = directory(prefix, key)
    try:
        children = [p for p in sorted(folder.iterdir()) if _own_folder(p)]
    except OSError:
        return []
    out = []
    for path in children:
        if _LEFTOVER.fullmatch(path.name) and _age(path) > LEFTOVER_AGE:
            out.append(path)
    state = _load(prefix, key)
    if state is None or state.get("active") not in answered(state):
        return out
    # Every family may still need the version that answered it last, because the active one can fail for it later.
    wanted = {state.get("active"), state.get("previous"), *answered(state)}
    explicit = {found[2] for path in keep if (found := install_of(path))}
    return out + [p for p in children if re.fullmatch(_name_pattern(key), p.name)
                  and p.name not in wanted and p.name not in explicit and _age(p) > STAGING_AGE]


def _process_paths(proc: Path):
    """Command line, working folder and loaded files of a Linux process, as far as they can be read."""
    for name in ("cmdline", "maps", "cwd"):
        try:
            if name == "cwd":
                yield os.readlink(proc / name) + "/"
            else:
                yield (proc / name).read_bytes().replace(b"\0", b"\n").decode("utf-8", "replace")
        except OSError:
            continue  # Ended meanwhile, or belongs to another user.


def in_use(root: Path) -> bool:
    """True when a process runs or has loaded a file of this install, or when that cannot be ruled out."""
    if os.name == "nt":
        try:
            for path in root.rglob("*"):
                if path.suffix.lower() in (".exe", ".dll", ".pyd"):
                    with open(path, "r+b"):  # Windows refuses to open a loaded program file for writing.
                        pass
        except OSError:
            return True
        return False
    if not sys.platform.startswith("linux"):
        return True
    needle = str(root.resolve()) + "/"
    for proc in Path("/proc").glob("[0-9]*"):
        if any(needle in text for text in _process_paths(proc)):
            return True
    return False


def discard(prefix: Path, key: str, name: str) -> bool:
    """Delete one surplus install. The rename makes it unselectable at once, even if the deletion is interrupted."""
    folder = directory(prefix, key)
    path = folder / name
    if Path(name).name != name or not _own_folder(path) or in_use(path):
        return False
    gone = folder / ("tmp" + uuid.uuid4().hex[:8])
    try:
        path.rename(gone)
    except OSError:
        return False
    shutil.rmtree(gone, ignore_errors=True)
    return not gone.exists()


def clean(prefix: Path, key: str, names: list[str], keep: tuple[Path, ...] = ()) -> int:
    """Delete these installs if they are still surplus. Return how many are gone."""
    with _guard(prefix, key):
        allowed = {path.name for path in surplus(prefix, key, keep)}
        return sum(discard(prefix, key, name) for name in names if name in allowed)
