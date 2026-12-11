"""Detects the Vulkan engine overflowing from dedicated VRAM into shared system memory (Windows).

Windows gives every process a dedicated-VRAM budget. A process that outgrows it keeps running, but WDDM moves
part of its buffers into shared memory (system RAM behind PCIe) and decode speed collapses: measured on
llama.cpp b13083 Vulkan, 72 tok/s fell to 10-47 tok/s with 1.1-2.3 GiB in shared memory.

With expert layers in RAM the engine's dedicated usage is not constant: buffers that are mapped for the
CPU<->GPU hand-over (host-visible VRAM) grow it by 1.1-1.7 GiB during the first long prompt. Whether a driver
does that cannot be known up front, so the guard watches the engine's own shared usage and, when it overflows,
switches the engine to the flat VRAM mode (`vulkan_flat_vram`), where usage stays level (+70 MiB measured).
"""

from __future__ import annotations

import time

SPILL_MIB = 900.0   # the engine's legitimate staging buffers stay below ~500 MiB of shared memory
SPILL_SAMPLES = 4   # consecutive samples: a spike while buffers are being moved is not an overflow
RESTART_IDLE_S = 20.0  # clients talk to the engine directly: a restart between two turns of an agent would drop the next one


class VramGuard:
    """Feed it the engine's shared-memory usage once per poll; `observe()` returns True when it trips."""

    def __init__(self) -> None:
        self.streak = 0
        self.tripped = False        # during the current engine run
        self.restart_pending = False
        self.idle_since: float | None = None
        self.event: dict | None = None  # last overflow, kept for the dashboard until the station restarts

    def end_run(self) -> None:
        """The engine stopped or restarted: the next run is judged on its own."""
        self.streak = 0
        self.tripped = False
        self.restart_pending = False
        self.idle_since = None

    def observe(self, shared_mib: float | None, *, now: float | None = None) -> bool:
        if shared_mib is None or self.tripped:
            return False
        if shared_mib < SPILL_MIB:
            self.streak = 0
            return False
        self.streak += 1
        if self.streak < SPILL_SAMPLES:
            return False
        self.tripped = True
        self.event = {"at": time.time() if now is None else now, "spill_mib": round(float(shared_mib)), "action": ""}
        return True

    def restart_due(self, idle: bool, *, now: float | None = None) -> bool:
        """True once a pending restart has seen the engine idle for RESTART_IDLE_S without a break."""
        if not self.restart_pending or not idle:
            self.idle_since = None
            return False
        now = time.monotonic() if now is None else now
        if self.idle_since is None:
            self.idle_since = now
        return now - self.idle_since >= RESTART_IDLE_S

    def describe(self, action: str) -> None:
        if self.event is not None:
            self.event["action"] = action

    def snapshot(self) -> dict:
        event = self.event or {}
        message = ""
        if event:
            gib = event["spill_mib"] / 1024.0
            message = f"VRAM guard: {gib:.1f} GiB of the engine overflowed into shared memory. {event.get('action') or ''}".strip()
        return {
            "tripped": bool(event),
            "restart_pending": self.restart_pending,
            "spill_mib": event.get("spill_mib", 0),
            "at": event.get("at", 0.0),
            "message": message,
        }
