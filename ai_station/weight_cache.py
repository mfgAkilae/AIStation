"""Bounded, process-owned locks on read-only weight files shared with local engines."""

from __future__ import annotations

import ctypes
import mmap
import os
import threading
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

from . import hardware

GIB = 1024 ** 3
PIN_CHUNK_BYTES = 128 * 1024 * 1024


class PinCancelled(Exception):
    """Raised when an in-flight background weight lock is cancelled."""


def _working_set(size: int) -> None:
    # VirtualLock requires the process minimum working set to cover all locked pages.
    kernel = ctypes.windll.kernel32
    handle = ctypes.c_void_p(-1)
    minimum = ctypes.c_size_t()
    maximum = ctypes.c_size_t()
    if not kernel.GetProcessWorkingSetSize(handle, ctypes.byref(minimum), ctypes.byref(maximum)):
        raise ctypes.WinError()
    target = size + 64 * 1024 ** 2
    if target > minimum.value:
        if not kernel.SetProcessWorkingSetSize(handle, ctypes.c_size_t(target),
                                             ctypes.c_size_t(max(maximum.value, target + 64 * 1024 ** 2))):
            raise ctypes.WinError()


def _file_signature(paths: tuple[Path, ...]) -> tuple[int, tuple[tuple[Path, int, int], ...]]:
    sig = []
    total = 0
    for path in paths:
        st = path.stat()
        total += st.st_size
        sig.append((path, st.st_size, st.st_mtime_ns))
    return total, tuple(sig)


def _pin(view: mmap.mmap, cancel: threading.Event | None = None) -> None:
    # Read-only mappings avoid private copies and Windows page-file commit charges.
    # Lock in bounded chunks so close(), cold unload, or reload can cancel promptly.
    address = ctypes.c_void_p()
    length = ctypes.c_ssize_t()
    ctypes.pythonapi.PyObject_AsReadBuffer(ctypes.py_object(view), ctypes.byref(address), ctypes.byref(length))
    base = int(address.value or 0)
    total = int(length.value)
    for offset in range(0, total, PIN_CHUNK_BYTES):
        if cancel is not None and cancel.is_set():
            raise PinCancelled()
        chunk = min(PIN_CHUNK_BYTES, total - offset)
        ptr = ctypes.c_void_p(base + offset)
        size = ctypes.c_size_t(chunk)
        if os.name == "nt":
            if not ctypes.windll.kernel32.VirtualLock(ptr, size):
                raise ctypes.WinError()
        elif ctypes.CDLL(None, use_errno=True).mlock(ptr, size):
            raise OSError(ctypes.get_errno(), "mlock failed, check the locked memory limit")


class WeightCache:
    """The pool serializes cache operations. Unmapping releases each lock."""

    def __init__(self, budget_gib: int):
        self.budget = budget_gib * GIB
        self.entries: OrderedDict[str, tuple[int, ExitStack]] = OrderedDict()
        self.files: dict[str, tuple[tuple[Path, int, int], ...]] = {}

    @property
    def used(self) -> int:
        return sum(size for size, _ in self.entries.values())

    def drop(self, name: str) -> None:
        self.files.pop(name, None)
        if name in self.entries:
            self.entries.pop(name)[1].close()

    def close(self) -> None:
        while self.entries:
            self.drop(next(iter(self.entries)))

    def touch_if_cached(self, name: str, paths: tuple[Path, ...]) -> bool:
        """Keep an existing lock when the exact same files are already pinned."""
        if not paths or name not in self.entries:
            return False
        expected = self.files.get(name)
        if expected is None:
            return False
        try:
            _, sig = _file_signature(paths)
        except OSError:
            return False
        if sig != expected:
            return False
        self.entries.move_to_end(name)
        return True

    def _next_victim(self, prefer_evict, protected) -> str | None:
        for group in (prefer_evict, self.entries):
            for name in self.entries:
                if name in group and name not in protected:
                    return name
        return None

    def trim(self, incoming: int = 0, *, prefer_evict=frozenset(), protected=frozenset()) -> list[str]:
        """Release oldest locks until the host has room for incoming weights."""
        released = []
        while self.entries and hardware.host_memory_gib()[1] * GIB < incoming + 8 * GIB:
            name = self._next_victim(prefer_evict, protected)
            if name is None:
                break
            self.drop(name)
            released.append(name)
        return released

    def measure(self, paths: tuple[Path, ...]) -> tuple[int, tuple[tuple[Path, int, int], ...]]:
        size, sig = _file_signature(paths)
        if not size:
            raise OSError("The model files are empty.")
        if size > self.budget:
            raise self._over_budget(size)
        return size, sig

    def _over_budget(self, size: int) -> OSError:
        return OSError(f"It needs {size / GIB:.1f} GiB and the RAM Parking Limit is {self.budget / GIB:.0f} GiB. "
                       "You can change the limit in Settings > Model & Engine.")

    def make_room(
        self,
        size: int,
        *,
        dynamic: bool = False,
        prefer_evict=frozenset(),
        protected=frozenset(),
        already_locked: bool = False,
        extra_locked: int = 0,
    ) -> None:
        while self.entries and self.used + size > self.budget:
            victim = self._next_victim(prefer_evict, protected)
            if victim is None:
                break
            self.drop(victim)
        if self.used + size > self.budget:
            raise self._over_budget(self.used + size)
        incoming = 0 if already_locked else size
        if dynamic:
            self.trim(incoming, prefer_evict=prefer_evict, protected=protected)
        free = hardware.host_memory_gib()[1]
        if free * GIB < incoming + 8 * GIB:
            raise OSError(f"It needs {incoming / GIB:.1f} GiB plus 8 GiB of headroom, and {free:.1f} GiB of RAM is free.")
        if os.name == "nt" and not already_locked:
            _working_set(self.used + size + extra_locked)

    def map_and_pin(
        self,
        paths: tuple[Path, ...],
        size: int,
        *,
        cancel: threading.Event | None = None,
    ) -> tuple[int, ExitStack]:
        with ExitStack() as stack:
            mapped = 0
            for path in paths:
                if cancel is not None and cancel.is_set():
                    raise PinCancelled()
                with path.open("rb") as file:
                    view = stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
                mapped += len(view)
                if mapped > size:
                    raise OSError("Weight files changed during offload")
                if cancel is None:
                    _pin(view)
                else:
                    _pin(view, cancel)
            return mapped, stack.pop_all()

    def park(
        self,
        name: str,
        paths: tuple[Path, ...],
        *,
        dynamic: bool = False,
        prefer_evict=frozenset(),
        protected=frozenset(),
        extra_locked: int = 0,
    ) -> None:
        if self.touch_if_cached(name, paths):
            return
        self.drop(name)
        size, sig = self.measure(paths)
        self.make_room(
            size, dynamic=dynamic, prefer_evict=prefer_evict,
            protected=protected, extra_locked=extra_locked,
        )
        mapped, stack = self.map_and_pin(paths, size)
        self.entries[name] = (mapped, stack)
        self.files[name] = sig
