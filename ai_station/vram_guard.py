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

import math
import time

SPILL_MIB = 900.0   # excess shared memory beyond CPU-offloaded MoE weights + legitimate Vulkan staging
SPILL_SAMPLES = 4   # consecutive samples: a spike while buffers are being moved is not an overflow
RESTART_IDLE_S = 20.0  # clients talk to the engine directly: a restart between two turns of an agent would drop the next one
HYBRID_STAGING_MIB = 450.0  # normal Vulkan host-mapped staging alongside --n-cpu-moe host tensors
MAX_EXTRA_RESERVE_MIB = 3072  # hard ceiling (3.0 GiB) for session-scoped Stage-2 VRAM cushion — never spirals
MAX_CUSHION_RESTARTS = 2      # at most 2 cushion-bump restarts per model session
MIN_CUSHION_STEP_MIB = 512    # minimum step (~2 MoE layers)
MAX_CUSHION_STEP_MIB = 2048   # maximum single step (~7 MoE layers): never under-corrects a 1.3-1.8 GiB spill
CUSHION_MARGIN_MIB = 384      # safety headroom above measured spill so a single restart clears it cleanly


def _cushion_step_mib(spill_mib: float) -> int:
    raw = int(math.ceil((max(0.0, float(spill_mib)) + CUSHION_MARGIN_MIB) / 256.0) * 256)
    return max(MIN_CUSHION_STEP_MIB, min(MAX_CUSHION_STEP_MIB, raw))


def real_spill_mib(
    shared_mib: float | None,
    *,
    offload_mib: float = 0.0,
    dedicated_used_mib: float | None = None,
    dedicated_total_mib: float | None = None,
    proc_dedicated_mib: float | None = None,
    budget_mib: float | None = None,
) -> float | None:
    """Estimate genuine WDDM dedicated->shared spillover (excluding intentional --n-cpu-moe host memory).

    On Windows Vulkan, `--n-cpu-moe` places CPU-offloaded MoE weights in host-pinned Vulkan memory, which
    WDDM reports inside `\\GPU Process Memory(*)\\Shared Usage`. That is expected host memory, not VRAM
    overflow — and a real WDDM eviction only happens when dedicated VRAM or the DXGI budget is tight.
    """
    if shared_mib is None:
        return None
    adapter_known = dedicated_used_mib is not None and dedicated_total_mib is not None and dedicated_total_mib > 0
    adapter_tight = (not adapter_known) or ((float(dedicated_total_mib) - float(dedicated_used_mib)) <= 1024.0)
    budget_valid = (
        budget_mib is not None
        and float(budget_mib) > 0
        and (not adapter_known or float(budget_mib) <= float(dedicated_total_mib))
    )
    adapter_budget_tight = (
        adapter_known
        and budget_valid
        and float(dedicated_used_mib) >= float(budget_mib) - 512.0
    )
    budget_tight = (
        proc_dedicated_mib is not None
        and budget_valid
        and float(proc_dedicated_mib) >= float(budget_mib) - 512.0
    )
    if adapter_known and not adapter_tight and not adapter_budget_tight and not budget_tight:
        return 0.0
    expected_host = (float(offload_mib) + HYBRID_STAGING_MIB) if offload_mib > 0 else 0.0
    return max(0.0, float(shared_mib) - expected_host)


class VramGuard:
    """Feed it the engine's shared-memory usage once per poll; `observe()` returns True when it trips."""

    def __init__(self) -> None:
        self.streak = 0
        self.tripped = False        # during the current engine run
        self.restart_pending = False
        self.idle_since: float | None = None
        self.event: dict | None = None  # last overflow, kept for the dashboard until the station restarts
        # Session-scoped Stage-2 VRAM reserve cushion (NEVER persisted to disk so stale settings cannot spiral).
        self.extra_reserve_mib: int = 0
        self.cushion_restarts: int = 0
        self._base_reserve_mib: int = 0
        self._cushion_bumped_this_run: bool = False

    def end_run(self) -> None:
        """The engine stopped or restarted: the next run is judged on its own."""
        self.streak = 0
        self.tripped = False
        self.restart_pending = False
        self.idle_since = None
        self._base_reserve_mib = self.extra_reserve_mib
        self._cushion_bumped_this_run = False

    def clear_event(self) -> None:
        """Clear run state, sticky dashboard notice, and any session-scoped VRAM cushion."""
        self.end_run()
        self.event = None
        self.extra_reserve_mib = 0
        self.cushion_restarts = 0
        self._base_reserve_mib = 0

    def stop_preserving_cushion(self) -> None:
        """Stop an overflowing run without discarding the pending recovery cushion for the next start."""
        self.end_run()
        if self.event is not None:
            if self.extra_reserve_mib > 0:
                self.event["action"] = (
                    f"Stopped after VRAM overflow. Next start will apply +{self.extra_reserve_mib / 1024:.1f} GiB VRAM reserve."
                )
            else:
                self.event["action"] = "Stopped after VRAM overflow. Next start will run in flat VRAM mode."

    def bump_cushion(self, spill_mib: float) -> int | None:
        """Raise the session-scoped Vulkan VRAM reserve to move more MoE layers off VRAM when flat mode still spills.

        Returns the new total extra reserve in MiB, or None once the hard cap / restart limit is reached.
        """
        if self.cushion_restarts >= MAX_CUSHION_RESTARTS or self.extra_reserve_mib >= MAX_EXTRA_RESERVE_MIB:
            return None
        base = self.extra_reserve_mib
        step = _cushion_step_mib(spill_mib)
        new_total = min(MAX_EXTRA_RESERVE_MIB, base + step)
        if new_total <= base:
            return None
        self._base_reserve_mib = base
        self.extra_reserve_mib = new_total
        self.cushion_restarts += 1
        self._cushion_bumped_this_run = True
        return new_total

    def note_higher_spill(self, spill_mib: float | None) -> int | None:
        """Track a growing spill while waiting for idle and widen the pending cushion without consuming a restart slot.

        Returns the upgraded extra reserve in MiB if widened, otherwise None.
        """
        if spill_mib is None or not self.tripped or self.event is None:
            return None
        rounded = round(float(spill_mib))
        if rounded <= int(self.event.get("spill_mib") or 0):
            return None
        self.event["spill_mib"] = rounded
        if not (self.restart_pending and self._cushion_bumped_this_run):
            return None
        upgraded = min(MAX_EXTRA_RESERVE_MIB, self._base_reserve_mib + _cushion_step_mib(spill_mib))
        if upgraded > self.extra_reserve_mib:
            self.extra_reserve_mib = upgraded
            return upgraded
        return None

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
            "extra_reserve_mib": self.extra_reserve_mib,
            "at": event.get("at", 0.0),
            "message": message,
        }
