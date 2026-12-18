"""Bounded, process-owned locks on read-only weight files shared with local engines."""

from __future__ import annotations

import ctypes
import mmap
import os
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

from . import hardware

GIB = 1024 ** 3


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


def _pin(view: mmap.mmap) -> None:
    # Read-only mappings avoid private copies and Windows page-file commit charges.
    address = ctypes.c_void_p()
    length = ctypes.c_ssize_t()
    ctypes.pythonapi.PyObject_AsReadBuffer(ctypes.py_object(view), ctypes.byref(address), ctypes.byref(length))
    size = ctypes.c_size_t(length.value)
    if os.name == "nt":
        if not ctypes.windll.kernel32.VirtualLock(address, size):
            raise ctypes.WinError()
    elif ctypes.CDLL(None, use_errno=True).mlock(address, size):
        raise OSError(ctypes.get_errno(), "mlock failed, check the locked memory limit")


class WeightCache:
    """The pool serializes cache operations. Unmapping releases each lock."""

    def __init__(self, budget_gib: int):
        self.budget = budget_gib * GIB
        self.entries: OrderedDict[str, tuple[int, ExitStack]] = OrderedDict()

    @property
    def used(self) -> int:
        return sum(size for size, _ in self.entries.values())

    def drop(self, name: str) -> None:
        if name in self.entries:
            self.entries.pop(name)[1].close()

    def close(self) -> None:
        while self.entries:
            self.drop(next(iter(self.entries)))

    def trim(self, incoming: int = 0) -> list[str]:
        """Release oldest locks until the host has room for incoming weights."""
        released = []
        while self.entries and hardware.host_memory_gib()[1] * GIB < incoming + 8 * GIB:
            name = next(iter(self.entries))
            self.drop(name)
            released.append(name)
        return released

    def park(self, name: str, paths: tuple[Path, ...], *, dynamic: bool = False) -> None:
        self.drop(name)
        size = sum(p.stat().st_size for p in paths)
        if not size or size > self.budget:
            raise OSError("Weights exceed the pool RAM budget or are unavailable")
        while self.entries and self.used + size > self.budget:
            self.drop(next(iter(self.entries)))
        if dynamic:
            self.trim(size)
        if hardware.host_memory_gib()[1] * GIB < size + 8 * GIB:
            raise OSError("Insufficient available RAM to retain weights and 8 GiB headroom")
        if os.name == "nt":
            _working_set(self.used + size)
        with ExitStack() as stack:
            mapped = 0
            for path in paths:
                with path.open("rb") as file:
                    view = stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
                mapped += len(view)
                if mapped > size:
                    raise OSError("Weight files changed during offload")
                _pin(view)
            self.entries[name] = (mapped, stack.pop_all())
