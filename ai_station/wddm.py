"""In-process Windows GPU telemetry for every vendor (ctypes only, no child process).

Four sources, each optional except the first two:

* DXGI          adapter list with the LUID that keys every other source
* PDH           `\\GPU Engine` / `\\GPU Adapter Memory` counters: utilization and dedicated/shared memory
* D3DKMT        the driver-neutral perf data Task Manager shows: temperature, fan speed, memory and core clock
* AMD ADL       Radeon sensors the neutral path lacks: power in watts, fan percent, PCIe link

A PowerShell/WMI query costs more than a second of CPU per sample and reads utilization from a
single-shot counter that is always zero; one sample here takes a few milliseconds and keeps the
PDH query open, so rate counters work.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from contextlib import contextmanager

IS_WINDOWS = os.name == "nt"

VENDOR_AMD = 0x1002
VENDOR_NVIDIA = 0x10DE
VENDOR_INTEL = 0x8086
VENDOR_NAMES = {VENDOR_AMD: "amd", VENDOR_NVIDIA: "nvidia", VENDOR_INTEL: "intel"}
DXGI_ADAPTER_FLAG_SOFTWARE = 2

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2

KMTQAITYPE_ADAPTERADDRESS = 6
KMTQAITYPE_NODEPERFDATA = 61
KMTQAITYPE_ADAPTERPERFDATA = 62
KMTQAITYPE_ADAPTERPERFDATA_CAPS = 63

# ADL_PMLOG sensor ids (adl_defines.h)
PMLOG_CLK_GFXCLK = 1
PMLOG_CLK_MEMCLK = 2
PMLOG_TEMPERATURE_EDGE = 8
PMLOG_FAN_RPM = 14
PMLOG_FAN_PERCENTAGE = 15
PMLOG_INFO_ACTIVITY_GFX = 19
PMLOG_ASIC_POWER = 23
PMLOG_TEMPERATURE_HOTSPOT = 27
PMLOG_TEMPERATURE_GFX = 28
PMLOG_GFX_POWER = 30
PMLOG_BUS_SPEED = 40
PMLOG_BUS_LANES = 41
PMLOG_SSTOTAL_POWERLIMIT = 47
PMLOG_SSDGPU_POWERLIMIT = 49
PMLOG_BOARD_POWER = 73
ADL_PMLOG_MAX_SENSORS = 256
ADL_VENDOR_AMD = 1002  # ADL reports the PCI vendor id in decimal digits

ADAPTER_REFRESH_SECONDS = 5.0
REGISTRY_REFRESH_SECONDS = 30.0
POWER_LIMIT_REFRESH_SECONDS = 30.0
ADL_MAX_FAILURES = 5
SENSOR_RETRY_SECONDS = 30.0


class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_ulong), ("d2", ctypes.c_ushort), ("d3", ctypes.c_ushort), ("d4", ctypes.c_ubyte * 8)]


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_ulong), ("HighPart", ctypes.c_long)]


class _DxgiAdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID), ("Flags", ctypes.c_uint),
    ]


class _DxgiVideoMemoryInfo(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


class _PdhFmtValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_ulong), ("doubleValue", ctypes.c_double)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PdhFmtValue)]


class _KmtOpenFromLuid(ctypes.Structure):
    _fields_ = [("AdapterLuid", _LUID), ("hAdapter", ctypes.c_uint)]


class _KmtQueryAdapterInfo(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint), ("Type", ctypes.c_uint), ("pData", ctypes.c_void_p), ("Size", ctypes.c_uint)]


class _KmtAdapterAddress(ctypes.Structure):
    _fields_ = [("BusNumber", ctypes.c_uint), ("DeviceNumber", ctypes.c_uint), ("FunctionNumber", ctypes.c_uint)]


class _KmtAdapterPerfData(ctypes.Structure):
    _fields_ = [
        ("PhysicalAdapterIndex", ctypes.c_ulong),
        ("MemoryFrequency", ctypes.c_ulonglong), ("MaxMemoryFrequency", ctypes.c_ulonglong),
        ("MaxMemoryFrequencyOC", ctypes.c_ulonglong), ("MemoryBandwidth", ctypes.c_ulonglong),
        ("PCIEBandwidth", ctypes.c_ulonglong),
        ("FanRPM", ctypes.c_ulong), ("Power", ctypes.c_ulong), ("Temperature", ctypes.c_ulong),
        ("PowerStateOverride", ctypes.c_ubyte),
    ]


class _KmtAdapterPerfCaps(ctypes.Structure):
    _fields_ = [
        ("PhysicalAdapterIndex", ctypes.c_ulong),
        ("MaxMemoryBandwidth", ctypes.c_ulonglong), ("MaxPCIEBandwidth", ctypes.c_ulonglong),
        ("MaxFanRPM", ctypes.c_ulong), ("TemperatureMax", ctypes.c_ulong), ("TemperatureWarning", ctypes.c_ulong),
    ]


class _KmtNodePerfData(ctypes.Structure):
    _fields_ = [
        ("NodeOrdinal", ctypes.c_uint), ("PhysicalAdapterIndex", ctypes.c_uint),
        ("Frequency", ctypes.c_ulonglong), ("MaxFrequency", ctypes.c_ulonglong), ("MaxFrequencyOC", ctypes.c_ulonglong),
        ("Voltage", ctypes.c_ulong), ("VoltageMax", ctypes.c_ulong), ("VoltageMaxOC", ctypes.c_ulong),
        ("MaxTransitionLatency", ctypes.c_ulonglong),
    ]


class _AdlAdapterInfo(ctypes.Structure):
    _fields_ = [
        ("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
        ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256), ("strDisplayName", ctypes.c_char * 256),
        ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int), ("strDriverPath", ctypes.c_char * 256),
        ("strDriverPathExt", ctypes.c_char * 256), ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int),
    ]


class _AdlSensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class _AdlPmLogData(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", _AdlSensor * ADL_PMLOG_MAX_SENSORS)]


class _AdlPmLogSensorLimits(ctypes.Structure):
    _fields_ = [("SensorLimits", (ctypes.c_int * 2) * ADL_PMLOG_MAX_SENSORS)]


def luid_key(high: int, low: int) -> str:
    """LUID as the PDH instance names spell it: `luid_0x00000000_0x000184d0` (lower case)."""
    return f"luid_0x{high & 0xFFFFFFFF:08x}_0x{low & 0xFFFFFFFF:08x}"


def _instance_luid(name: str) -> str | None:
    low = name.lower()
    start = low.find("luid_0x")
    if start < 0:
        return None
    key = low[start:start + 26]
    return key if len(key) == 26 else None


def aggregate_engine_util(items: list[tuple[str, float]]) -> dict[str, float]:
    """Per-adapter utilization from `\\GPU Engine(*)\\Utilization Percentage` instances.

    Each instance is one process on one engine (`pid_N_luid_..._phys_0_eng_3_engtype_3D`). An engine's
    load is the sum over processes; the adapter's load is its busiest engine, as Task Manager reports it.
    """
    per_engine: dict[tuple[str, str], float] = {}
    for name, value in items:
        luid = _instance_luid(name)
        if luid is None or value != value or value < 0:
            continue
        low = name.lower()
        pos = low.find("_eng_")
        engine = low[pos:] if pos >= 0 else ""
        per_engine[(luid, engine)] = per_engine.get((luid, engine), 0.0) + value
    out: dict[str, float] = {}
    for (luid, _engine), value in per_engine.items():
        out[luid] = max(out.get(luid, 0.0), min(100.0, value))
    return {k: round(v, 1) for k, v in out.items()}


def aggregate_adapter_memory(items: list[tuple[str, float]]) -> dict[str, float]:
    """MiB per adapter LUID from `\\GPU Adapter Memory(*)` instances (largest physical adapter wins)."""
    out: dict[str, float] = {}
    for name, value in items:
        luid = _instance_luid(name)
        if luid is None or value != value or value < 0:
            continue
        out[luid] = max(out.get(luid, 0.0), value / (1024.0 * 1024.0))
    return {k: round(v, 1) for k, v in out.items()}


def process_memory_mib(items: list[tuple[str, float]], pid: int) -> float:
    """MiB one process holds, summed over adapters, from `\\GPU Process Memory(*)` instances (`pid_N_luid_...`)."""
    prefix = f"pid_{int(pid)}_"
    total = sum(value for name, value in items if name.lower().startswith(prefix) and value == value and value > 0)
    return round(total / (1024.0 * 1024.0), 1)


def decode_pmlog(sensors: dict[int, int]) -> dict:
    """Map supported ADL PMLog sensor values to the row fields the dashboard reads."""

    def pick(*ids: int) -> int | None:
        for sid in ids:
            if sid in sensors:
                return sensors[sid]
        return None

    def pick_range(lo: int, hi: int, *ids: int) -> int | None:
        for sid in ids:
            val = sensors.get(sid)
            if val is not None and lo <= val < hi:
                return val
        return None

    out: dict = {}
    temp = pick(PMLOG_TEMPERATURE_EDGE, PMLOG_TEMPERATURE_GFX, PMLOG_TEMPERATURE_HOTSPOT)
    if temp is not None and 0 < temp < 150:
        out["temp"] = float(temp)
    fan_pct = pick(PMLOG_FAN_PERCENTAGE)
    if fan_pct is not None and 0 <= fan_pct <= 100:
        out["fan"] = float(fan_pct)
    fan_rpm = pick(PMLOG_FAN_RPM)
    if fan_rpm is not None and 0 <= fan_rpm < 20_000:
        out["fan_rpm"] = int(fan_rpm)
    # RDNA3+ report total board power (73); RDNA2 (e.g. RX 6800 XT) reports ASIC power (23).
    power = pick_range(1, 1_000, PMLOG_BOARD_POWER, PMLOG_ASIC_POWER)
    if power is not None:
        out["power"] = float(power)
    gfx_power = pick_range(1, 1_000, PMLOG_GFX_POWER)
    if gfx_power is not None:
        out["power_gfx"] = float(gfx_power)
    power_limit = pick_range(10, 1_000, PMLOG_SSDGPU_POWERLIMIT, PMLOG_SSTOTAL_POWERLIMIT)
    if power_limit is not None:
        out["power_limit"] = float(power_limit)
    clock = pick(PMLOG_CLK_GFXCLK)
    if clock is not None and 0 < clock < 10_000:
        out["sm_clock"] = int(clock)
    mem_clock = pick(PMLOG_CLK_MEMCLK)
    if mem_clock is not None and 0 < mem_clock < 20_000:
        out["mem_clock"] = int(mem_clock)
    activity = pick(PMLOG_INFO_ACTIVITY_GFX)
    if activity is not None and 0 <= activity <= 100:
        out["util"] = float(activity)
    gen, lanes = pick(PMLOG_BUS_SPEED), pick(PMLOG_BUS_LANES)
    if gen is not None and lanes is not None and 1 <= gen <= 7 and 1 <= lanes <= 32:
        out["pcie_gen"] = int(gen)
        out["pcie_width"] = int(lanes)
    return out


def decode_pmlog_limits(
    limits: dict[int, tuple[int, int]],
    *,
    sensors: dict[int, int] | None = None,
) -> dict:
    """Extract plausible wattage ceilings from `ADL2_Adapter_PMLog_SensorLimits_Get` (`{sid: (min, max)}`)."""

    def _max_watts(sid: int, min_cap: int = 10) -> float | None:
        pair = limits.get(sid)
        if not pair or len(pair) < 2:
            return None
        lo, hi = int(pair[0]), int(pair[1])
        if 0 <= lo < hi and min_cap <= hi < 1_000:
            return float(hi)
        return None

    out: dict = {}
    s = sensors or {}
    has_board = PMLOG_BOARD_POWER in s and 0 < s[PMLOG_BOARD_POWER] < 1_000
    has_asic = PMLOG_ASIC_POWER in s and 0 < s[PMLOG_ASIC_POWER] < 1_000
    order = (
        (PMLOG_BOARD_POWER, PMLOG_ASIC_POWER)
        if has_board or not has_asic
        else (PMLOG_ASIC_POWER, PMLOG_BOARD_POWER)
    )
    for sid in order:
        cap = _max_watts(sid, min_cap=10)
        if cap is not None:
            out["power_limit"] = cap
            break
    gfx_cap = _max_watts(PMLOG_GFX_POWER, min_cap=5)
    if gfx_cap is not None:
        out["power_limit_gfx"] = gfx_cap
    return out


def pick_adl_adapter(adl_adapters: list[dict], *, name: str, device_id: int, twins: int = 1) -> int | None:
    """ADL index of the card DXGI reports as `name`/`device_id`, or None unless the mapping is certain.

    A wrong match would show another GPU's temperature, power and load, so two identical cards (`twins`)
    and cards ADL does not list stay without ADL sensors instead of borrowing a neighbour's.
    """
    if twins != 1:
        return None
    dev = f"dev_{device_id & 0xFFFF:04x}"
    found = [a for a in adl_adapters if dev in str(a.get("pnp") or "").lower()]
    if not found:
        norm = lambda s: str(s or "").strip().lower().removeprefix("amd ").strip()
        target = norm(name)
        found = [a for a in adl_adapters if norm(a.get("name")) == target]
    return int(found[0]["index"]) if len(found) == 1 else None


def decode_kmt(perf: dict, caps: dict | None, node: dict | None) -> dict:
    """Map D3DKMT adapter/node perf data to row fields (temperature arrives in tenths of a degree)."""
    out: dict = {}
    temp = perf.get("Temperature") or 0
    if 0 < temp < 1_500:
        out["temp"] = round(temp / 10.0, 1)
    rpm = perf.get("FanRPM") or 0
    max_rpm = (caps or {}).get("MaxFanRPM") or 0
    if max_rpm > 0 and 0 <= rpm <= max_rpm * 1.2:
        out["fan"] = round(min(100.0, 100.0 * rpm / max_rpm), 0)
        out["fan_rpm"] = int(rpm)
    mem_hz = perf.get("MemoryFrequency") or 0
    if mem_hz > 0:
        out["mem_clock"] = int(round(mem_hz / 1e6))
    core_hz = (node or {}).get("Frequency") or 0
    if core_hz > 0:
        out["sm_clock"] = int(round(core_hz / 1e6))
    return out


def _vtable_call(ptr: ctypes.c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


def _struct_dict(value: ctypes.Structure) -> dict:
    return {name: getattr(value, name) for name, _ in value._fields_}


class _OutputDesc(ctypes.Structure):
    _fields_ = [
        ("DeviceName", ctypes.c_wchar * 32), ("DesktopCoordinates", ctypes.c_long * 4),
        ("AttachedToDesktop", ctypes.c_int), ("Rotation", ctypes.c_int), ("Monitor", ctypes.c_void_p),
    ]


def _desktop_output(adapter: ctypes.c_void_p) -> bool | None:
    """Check all DXGI outputs. An unavailable display query is not evidence of a headless GPU."""
    enum = _vtable_call(adapter, 7, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
    known = True
    for index in range(32):
        output = ctypes.c_void_p()
        status = enum(adapter, index, ctypes.byref(output))
        if status & 0xFFFFFFFF == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
            return False if known else None
        if status or not output:
            return None
        try:
            desc = _OutputDesc()
            if _vtable_call(output, 7, ctypes.c_long, ctypes.POINTER(_OutputDesc))(output, ctypes.byref(desc)):
                known = False
            elif desc.AttachedToDesktop:
                return True
        finally:
            _vtable_call(output, 2, ctypes.c_ulong)(output)
    return None


def _process_budget_mib(adapter: ctypes.c_void_p) -> float | None:
    """Dedicated VRAM Windows lets one process hold on this adapter (IDXGIAdapter3::QueryVideoMemoryInfo).

    Above this budget WDDM moves the process's buffers into shared system memory, which costs most of the
    speed; it sits below the card's size even on an idle card (768 MiB below on the cards measured).
    """
    iid_adapter3 = _GUID(0x645967A4, 0x1392, 0x4310, (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD))
    adapter3 = ctypes.c_void_p()
    query = _vtable_call(adapter, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
    if query(adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3)) != 0 or not adapter3:
        return None
    try:
        info = _DxgiVideoMemoryInfo()
        call = _vtable_call(adapter3, 14, ctypes.c_long, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(_DxgiVideoMemoryInfo))
        if call(adapter3, 0, 0, ctypes.byref(info)) != 0 or info.Budget <= 0:  # node 0, local segment group
            return None
        return round(info.Budget / (1024.0 * 1024.0), 1)
    finally:
        _vtable_call(adapter3, 2, ctypes.c_ulong)(adapter3)


def enumerate_adapters() -> list[dict]:
    """Hardware adapters from DXGI: name, vendor, dedicated memory, per-process budget and LUID."""
    dxgi = ctypes.WinDLL("dxgi")
    dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    dxgi.CreateDXGIFactory1.restype = ctypes.c_long
    iid_factory1 = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0 or not factory:
        raise OSError("CreateDXGIFactory1 failed")
    rows: list[dict] = []
    try:
        for index in range(32):
            adapter = ctypes.c_void_p()
            enum_adapters1 = _vtable_call(factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
            if enum_adapters1(factory, index, ctypes.byref(adapter)) != 0 or not adapter:
                break
            try:
                desc = _DxgiAdapterDesc1()
                if _vtable_call(adapter, 10, ctypes.c_long, ctypes.POINTER(_DxgiAdapterDesc1))(adapter, ctypes.byref(desc)) != 0:
                    continue
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE:
                    continue
                try:
                    budget = _process_budget_mib(adapter)
                except Exception:
                    budget = None
                rows.append({
                    "name": str(desc.Description).strip(),
                    "vendor_id": int(desc.VendorId),
                    "device_id": int(desc.DeviceId),
                    "mem_total": round(desc.DedicatedVideoMemory / (1024.0 * 1024.0)),
                    "mem_budget": budget,
                    "display_active": _desktop_output(adapter),
                    "luid": (int(desc.AdapterLuid.HighPart), int(desc.AdapterLuid.LowPart)),
                })
            finally:
                _vtable_call(adapter, 2, ctypes.c_ulong)(adapter)
    finally:
        _vtable_call(factory, 2, ctypes.c_ulong)(factory)
    return rows


def merge_repeated_adapters(adapters: list[dict], address) -> list[dict]:
    """One entry per card. Windows can list a single card several times, each time under another LUID.

    `address(luid)` returns the PCI address, which tells a repeated entry from a second card of the same model. Without
    an address the entry stays.
    """
    out: list[dict] = []
    seen: dict[tuple, dict] = {}
    models = [(a.get("vendor_id"), a.get("device_id"), a.get("name")) for a in adapters]
    for adapter, model in zip(adapters, models):
        where = address(adapter["luid"]) if models.count(model) > 1 else None
        first = seen.get((model, where)) if where else None
        if first is None:
            out.append(adapter)
            if where:
                seen[(model, where)] = adapter
            continue
        first.setdefault("luids", [first["luid"]]).append(adapter["luid"])
        first["display_active"] = first.get("display_active") or adapter.get("display_active")
    return out


def registry_adapter_info() -> dict[str, dict]:
    """Exact VRAM size and driver version per adapter name from the display class registry key."""
    import winreg

    out: dict[str, dict] = {}
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
    except OSError:
        return out
    with root:
        for index in range(64):
            try:
                sub = winreg.EnumKey(root, index)
            except OSError:
                break
            if not (len(sub) == 4 and sub.isdigit()):
                continue
            try:
                with winreg.OpenKey(root, sub) as key:
                    desc = str(winreg.QueryValueEx(key, "DriverDesc")[0])
                    info: dict = {}
                    try:
                        info["driver"] = str(winreg.QueryValueEx(key, "DriverVersion")[0])
                    except OSError:
                        pass
                    try:
                        raw = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0]
                        size = int.from_bytes(raw[:8], "little") if isinstance(raw, (bytes, bytearray)) else int(raw)
                        if size > 0:
                            info["mem_total"] = round(size / (1024.0 * 1024.0))
                    except (OSError, TypeError, ValueError):
                        pass
                    out.setdefault(desc, {}).update(info)
            except OSError:
                continue
    return out


class _PdhQuery:
    """One open PDH query with wildcard GPU counters; instances refresh on every collect."""

    PATHS = {
        "util": r"\GPU Engine(*)\Utilization Percentage",
        "dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "shared": r"\GPU Adapter Memory(*)\Shared Usage",
        "proc_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "proc_shared": r"\GPU Process Memory(*)\Shared Usage",
    }

    def __init__(self) -> None:
        self._pdh = ctypes.WinDLL("pdh")
        p = self._pdh
        p.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        p.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        p.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        p.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        p.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p,
        ]
        for fn in (p.PdhOpenQueryW, p.PdhAddEnglishCounterW, p.PdhCollectQueryData, p.PdhCloseQuery,
                   p.PdhGetFormattedCounterArrayW):
            fn.restype = ctypes.c_ulong
        self._query = ctypes.c_void_p()
        if p.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
            raise OSError("PdhOpenQuery failed")
        self._counters: dict[str, ctypes.c_void_p] = {}
        for key, path in self.PATHS.items():
            handle = ctypes.c_void_p()
            if p.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(handle)) == 0:
                self._counters[key] = handle
        if "dedicated" not in self._counters:
            self.close()
            raise OSError("GPU performance counters unavailable")

    def close(self) -> None:
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            self._query = ctypes.c_void_p()

    def _read(self, key: str) -> list[tuple[str, float]]:
        handle = self._counters.get(key)
        if handle is None:
            return []
        fmt = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(handle, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if status != PDH_MORE_DATA or size.value == 0:
            return []
        # Instances can appear between the two calls; leave room so the second call still fits.
        size = ctypes.c_ulong(size.value + 16_384)
        buf = ctypes.create_string_buffer(size.value)
        status = self._pdh.PdhGetFormattedCounterArrayW(handle, fmt, ctypes.byref(size), ctypes.byref(count), buf)
        if status != 0:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_PdhItem))
        out: list[tuple[str, float]] = []
        for i in range(count.value):
            item = items[i]
            if item.FmtValue.CStatus in (0, 1) and item.szName:  # PDH_CSTATUS_VALID_DATA / NEW_DATA
                out.append((item.szName, float(item.FmtValue.doubleValue)))
        return out

    def process_memory(self, pid: int) -> dict[str, float] | None:
        """Dedicated and shared MiB of one process, from the data of the last collect."""
        if "proc_shared" not in self._counters:
            return None
        return {
            "dedicated": process_memory_mib(self._read("proc_dedicated"), pid),
            "shared": process_memory_mib(self._read("proc_shared"), pid),
        }

    def sample(self) -> dict[str, dict[str, float]]:
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            raise OSError("PdhCollectQueryData failed")
        util_items = self._read("util")
        return {
            "util": aggregate_engine_util(util_items) if util_items else {},
            "util_ready": {"ok": 1.0} if util_items else {},
            "dedicated": aggregate_adapter_memory(self._read("dedicated")),
            "shared": aggregate_adapter_memory(self._read("shared")),
        }


class _Kmt:
    """Driver-neutral adapter perf data (WDDM 2.4+), the source of Task Manager's GPU temperature."""

    def __init__(self) -> None:
        gdi = ctypes.WinDLL("gdi32")
        self._open = gdi.D3DKMTOpenAdapterFromLuid
        self._query = gdi.D3DKMTQueryAdapterInfo
        self._close = gdi.D3DKMTCloseAdapter
        for fn in (self._open, self._query, self._close):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_long

    def _info(self, handle: int, kind: int, data: ctypes.Structure) -> dict | None:
        query = _KmtQueryAdapterInfo(handle, kind, ctypes.cast(ctypes.byref(data), ctypes.c_void_p), ctypes.sizeof(data))
        return _struct_dict(data) if self._query(ctypes.byref(query)) == 0 else None

    @contextmanager
    def _adapter(self, luid: tuple[int, int]):
        """The open adapter, or None."""
        opened = _KmtOpenFromLuid()
        opened.AdapterLuid.HighPart, opened.AdapterLuid.LowPart = luid
        if self._open(ctypes.byref(opened)) != 0:
            yield None
            return
        try:
            yield opened.hAdapter
        finally:
            handle = ctypes.c_uint(opened.hAdapter)
            self._close(ctypes.byref(handle))

    def read(self, luid: tuple[int, int]) -> dict:
        with self._adapter(luid) as handle:
            perf = self._info(handle, KMTQAITYPE_ADAPTERPERFDATA, _KmtAdapterPerfData()) if handle else None
            if perf is None:
                return {}
            caps = self._info(handle, KMTQAITYPE_ADAPTERPERFDATA_CAPS, _KmtAdapterPerfCaps())
            node = self._info(handle, KMTQAITYPE_NODEPERFDATA, _KmtNodePerfData())
            return decode_kmt(perf, caps, node)

    def address(self, luid: tuple[int, int]) -> tuple[int, int, int] | None:
        """PCI bus, device and function. None for an adapter without a PCI address."""
        with self._adapter(luid) as handle:
            info = self._info(handle, KMTQAITYPE_ADAPTERADDRESS, _KmtAdapterAddress()) if handle else None
        if info is None or info["BusNumber"] == 0xFFFFFFFF:
            return None
        return info["BusNumber"], info["DeviceNumber"], info["FunctionNumber"]


class _Adl:
    """AMD Display Library sensors (PMLog). The driver ships atiadlxx.dll; without it this stays inert."""

    def __init__(self) -> None:
        self._dll = ctypes.CDLL("atiadlxx.dll")
        self._buffers: list = []
        self._malloc = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(self._alloc)
        d = self._dll
        d.ADL2_Main_Control_Create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        d.ADL2_Main_Control_Destroy.argtypes = [ctypes.c_void_p]
        d.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        d.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        d.ADL2_New_QueryPMLogData_Get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_AdlPmLogData)]
        for fn in (d.ADL2_Main_Control_Create, d.ADL2_Main_Control_Destroy, d.ADL2_Adapter_NumberOfAdapters_Get,
                   d.ADL2_Adapter_AdapterInfo_Get, d.ADL2_New_QueryPMLogData_Get):
            fn.restype = ctypes.c_int
        self._active_get = getattr(d, "ADL2_Adapter_Active_Get", None)
        if self._active_get is not None:
            self._active_get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            self._active_get.restype = ctypes.c_int
        self._od6_power = getattr(d, "ADL2_Overdrive6_CurrentPower_Get", None)
        if self._od6_power is not None:
            self._od6_power.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            self._od6_power.restype = ctypes.c_int
        self._pmlog_limits = getattr(d, "ADL2_Adapter_PMLog_SensorLimits_Get", None)
        if self._pmlog_limits is not None:
            self._pmlog_limits.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_AdlPmLogSensorLimits)]
            self._pmlog_limits.restype = ctypes.c_int
        self._limits_cache: dict[int, tuple[float, dict[int, tuple[int, int]]]] = {}
        self._ctx = ctypes.c_void_p()
        if d.ADL2_Main_Control_Create(self._malloc, 1, ctypes.byref(self._ctx)) != 0:
            raise OSError("ADL2_Main_Control_Create failed")
        try:
            self._adapters = self._list_adapters()
        except Exception:
            self.close()
            raise
        self.failures = 0

    def close(self) -> None:
        if self._ctx:
            self._dll.ADL2_Main_Control_Destroy(self._ctx)
            self._ctx = None

    def _alloc(self, size: int) -> int:
        buf = ctypes.create_string_buffer(max(1, int(size)))
        self._buffers.append(buf)
        del self._buffers[:-64]
        return ctypes.addressof(buf)

    def _is_active(self, index: int) -> int:
        if self._active_get is None:
            return 0
        flag = ctypes.c_int(0)
        return 1 if (self._active_get(self._ctx, index, ctypes.byref(flag)) == 0 and flag.value) else 0

    def _list_adapters(self) -> list[dict]:
        """name, ordered ADL connector indices, and PnP id once per physical AMD card."""
        count = ctypes.c_int(0)
        if self._dll.ADL2_Adapter_NumberOfAdapters_Get(self._ctx, ctypes.byref(count)) != 0 or count.value <= 0:
            return []
        infos = (_AdlAdapterInfo * count.value)()
        if self._dll.ADL2_Adapter_AdapterInfo_Get(self._ctx, infos, ctypes.sizeof(infos)) != 0:
            return []
        grouped: dict[tuple[int, int], list[tuple[tuple[int, int, int], int, str, str]]] = {}
        for info in infos:
            if info.iVendorID not in (ADL_VENDOR_AMD, VENDOR_AMD) or (not info.iPresent and not info.iExist):
                continue
            bus_key = (int(info.iBusNumber), int(info.iDeviceNumber))
            idx = int(info.iAdapterIndex)
            rank = (self._is_active(idx), 1 if info.iPresent else 0, 1 if info.iExist else 0)
            name = info.strAdapterName.decode("mbcs", "replace").strip()
            pnp = info.strPNPString.decode("mbcs", "replace").strip()
            grouped.setdefault(bus_key, []).append((rank, idx, name, pnp))
        out: list[dict] = []
        for entries in grouped.values():
            entries.sort(key=lambda item: item[0], reverse=True)
            indices = [item[1] for item in entries]
            best_name = next((item[2] for item in entries if item[2]), "")
            best_pnp = next((item[3] for item in entries if item[3]), "")
            out.append({"name": best_name, "index": indices[0], "indices": indices, "pnp": best_pnp})
        return out

    def _read_od6_power(self, index: int) -> float | None:
        if self._od6_power is None:
            return None
        raw = ctypes.c_int(0)
        if self._od6_power(self._ctx, index, 0, ctypes.byref(raw)) == 0:
            watts = raw.value / 256.0
            if 0.0 < watts < 1_000.0:
                return round(watts, 1)
        return None

    def _read_pmlog_limits(self, index: int) -> dict[int, tuple[int, int]]:
        if self._pmlog_limits is None:
            return {}
        now = time.monotonic()
        cached = self._limits_cache.get(index)
        if cached is not None and now - cached[0] < POWER_LIMIT_REFRESH_SECONDS:
            return cached[1]
        limits = _AdlPmLogSensorLimits()
        raw: dict[int, tuple[int, int]] = {}
        try:
            if self._pmlog_limits(self._ctx, index, ctypes.byref(limits)) == 0:
                for sid in (PMLOG_BOARD_POWER, PMLOG_ASIC_POWER, PMLOG_GFX_POWER):
                    raw[sid] = (int(limits.SensorLimits[sid][0]), int(limits.SensorLimits[sid][1]))
        except Exception:
            raw = {}
        self._limits_cache[index] = (now, raw)
        return raw

    def read(self, name: str, device_id: int, twins: int = 1) -> dict:
        """Sensors of the AMD card DXGI calls `name`; empty when ADL cannot be mapped to it with certainty."""
        index = pick_adl_adapter(self._adapters, name=name, device_id=device_id, twins=twins)
        if index is None:
            self.failures += 1
            return {}
        card = next((a for a in self._adapters if a["index"] == index), None)
        candidates = list(card.get("indices") or [index]) if card else [index]
        for idx in candidates:
            data = _AdlPmLogData()
            if self._dll.ADL2_New_QueryPMLogData_Get(self._ctx, idx, ctypes.byref(data)) != 0:
                continue
            sensors = {i: int(data.sensors[i].value) for i in range(ADL_PMLOG_MAX_SENSORS) if data.sensors[i].supported}
            decoded = decode_pmlog(sensors)
            if "power" not in decoded:
                pwr = self._read_od6_power(idx)
                if pwr is not None:
                    decoded["power"] = pwr
            if decoded:
                if ("power" in decoded and "power_limit" not in decoded) or "power_gfx" in decoded:
                    lim_fields = decode_pmlog_limits(self._read_pmlog_limits(idx), sensors=sensors)
                    if "power" in decoded and "power_limit" not in decoded and "power_limit" in lim_fields:
                        decoded["power_limit"] = lim_fields["power_limit"]
                    if "power_gfx" in decoded and "power_limit_gfx" in lim_fields:
                        decoded["power_limit_gfx"] = lim_fields["power_limit_gfx"]
                self.failures = 0
                if card is not None and candidates[0] != idx:
                    card["indices"] = [idx, *(c for c in candidates if c != idx)]
                    card["index"] = idx
                return decoded
        # Last resort: Overdrive6 power even if PMLog returned unsupported
        for idx in candidates:
            pwr = self._read_od6_power(idx)
            if pwr is not None:
                self.failures = 0
                out = {"power": pwr}
                lim_fields = decode_pmlog_limits(self._read_pmlog_limits(idx))
                if "power_limit" in lim_fields:
                    out["power_limit"] = lim_fields["power_limit"]
                return out
        self.failures += 1
        return {}


def _largest(values: dict[str, float], keys: list[str]) -> float | None:
    return max((values[key] for key in keys if key in values), default=None)


class WddmSampler:
    """Samples every hardware adapter; retry failed sensor sources after a cooldown."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pdh: _PdhQuery | None = None
        self._kmt: _Kmt | None = None
        self._kmt_retry_at = 0.0
        self._adl: _Adl | None = None
        self._adl_retry_at = 0.0
        self._adapters: list[dict] = []
        self._registry: dict[str, dict] = {}
        self._adapters_at = 0.0
        self._registry_at = 0.0

    def invalidate_adapters(self) -> None:
        """Force the next `sample()` to re-query DXGI adapters and live per-process VRAM budgets."""
        with self._lock:
            self._adapters_at = 0.0

    def _refresh_adapters(self, now: float) -> None:
        if not self._adapters or now - self._adapters_at >= ADAPTER_REFRESH_SECONDS:
            self._adapters = merge_repeated_adapters(enumerate_adapters(), self._address)
            self._adapters_at = now
        if self._registry_at <= 0.0 or now - self._registry_at >= REGISTRY_REFRESH_SECONDS:
            try:
                self._registry = registry_adapter_info()
            except Exception:
                self._registry = {}
            self._registry_at = now

    def _address(self, luid: tuple[int, int]) -> tuple[int, int, int] | None:
        try:
            if self._kmt is None:
                self._kmt = _Kmt()
            return self._kmt.address(luid)
        except Exception:
            return None

    def _kmt_read(self, luid: tuple[int, int]) -> dict:
        if time.monotonic() < self._kmt_retry_at:
            return {}
        try:
            if self._kmt is None:
                self._kmt = _Kmt()
            return self._kmt.read(luid)
        except Exception:
            self._kmt = None
            self._kmt_retry_at = time.monotonic() + SENSOR_RETRY_SECONDS
            return {}

    def _adl_read(self, name: str, device_id: int, twins: int) -> dict:
        if time.monotonic() < self._adl_retry_at:
            return {}
        try:
            if self._adl is None:
                self._adl = _Adl()
            out = self._adl.read(name, device_id, twins)
            if self._adl.failures < ADL_MAX_FAILURES:
                return out
        except Exception:
            pass
        self._adl_retry_at = time.monotonic() + SENSOR_RETRY_SECONDS
        old, self._adl = self._adl, None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        return {}

    def sample(self) -> list[dict]:
        """One row per hardware adapter. Raises when DXGI or the GPU counters are unavailable."""
        if not IS_WINDOWS:
            raise OSError("WDDM telemetry is Windows-only")
        with self._lock:
            now = time.time()
            self._refresh_adapters(now)
            if self._pdh is None:
                self._pdh = _PdhQuery()
            try:
                counters = self._pdh.sample()
            except OSError:
                self._pdh.close()
                self._pdh = None
                raise
            rows: list[dict] = []
            amd_devices = [a["device_id"] for a in self._adapters if a["vendor_id"] == VENDOR_AMD]
            for index, adapter in enumerate(self._adapters):
                keys = [luid_key(*luid) for luid in adapter.get("luids") or [adapter["luid"]]]
                reg = self._registry.get(adapter["name"], {})
                mem_total = float(reg.get("mem_total") or adapter["mem_total"] or 0.0)
                mem_used = _largest(counters["dedicated"], keys)
                row: dict = {
                    "index": index,
                    "name": adapter["name"],
                    "vendor": VENDOR_NAMES.get(adapter["vendor_id"], "unknown"),
                    "util": (_largest(counters["util"], keys) or 0.0) if counters["util_ready"] else None,
                    "mem_used": mem_used,
                    "mem_total": mem_total if mem_total > 0 else None,
                    "mem_free": max(0.0, mem_total - mem_used) if (mem_total > 0 and mem_used is not None) else None,
                    "mem_shared": _largest(counters["shared"], keys),
                    "mem_budget": adapter.get("mem_budget"),
                    "display_active": adapter.get("display_active"),
                    "power": None, "power_limit": None, "temp": None, "fan": None,
                    "driver": reg.get("driver"),
                    "source": "windows-wddm",
                }
                sensors = self._kmt_read(adapter["luid"])
                if adapter["vendor_id"] == VENDOR_AMD:
                    # The driver's own activity sensor (what Adrenalin shows) beats the WDDM engine counter,
                    # which reports scheduler time and reads about half as high under compute load.
                    twins = amd_devices.count(adapter["device_id"])
                    sensors.update(self._adl_read(adapter["name"], adapter["device_id"], twins))
                for field, value in sensors.items():
                    if value is not None:
                        row[field] = value
                rows.append(row)
            return rows


    def process_memory(self, pid: int) -> dict[str, float] | None:
        """VRAM of one process as of the last `sample()`; None before the first sample or without counters."""
        with self._lock:
            if self._pdh is None:
                return None
            try:
                return self._pdh.process_memory(pid)
            except Exception:
                return None


_SAMPLER: WddmSampler | None = None
_SAMPLER_LOCK = threading.Lock()


def sample() -> list[dict]:
    """Rows from the process-wide sampler (keeps the PDH query open between calls)."""
    global _SAMPLER
    with _SAMPLER_LOCK:
        if _SAMPLER is None:
            _SAMPLER = WddmSampler()
        sampler = _SAMPLER
    return sampler.sample()


def invalidate_adapters() -> None:
    """Force the next `sample()` to refresh DXGI adapter budgets (no-op on non-Windows or before first sample)."""
    if not IS_WINDOWS or _SAMPLER is None:
        return
    _SAMPLER.invalidate_adapters()


def process_memory(pid: int | None) -> dict[str, float] | None:
    """Dedicated/shared VRAM (MiB) of process `pid` from the process-wide sampler, or None when unknown."""
    if not IS_WINDOWS or not pid or _SAMPLER is None:
        return None
    return _SAMPLER.process_memory(int(pid))
