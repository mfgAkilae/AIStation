"""Start the installed Basalt server with its own dependencies."""
import os
from pathlib import Path
import runpy
import sys


def drop_tool_grammar():
    """Let GLM-5 write tool calls freely. JSON formats keep their grammar.

    Basalt's grammar for this model allows <arg_key> before the first argument only. The parser then loses every
    later argument. This affects all releases up to at least 0.10.0.
    """
    from serve import service_load

    real = service_load.grammar_spec

    def grammar_spec(enabled, tools, *args, **kwargs):
        return None if tools else real(enabled, tools, *args, **kwargs)

    service_load.grammar_spec = grammar_spec


def main():
    root = Path(sys.argv.pop(1))
    memory = sys.argv.pop(1)
    vendor_override = os.environ.pop("AI_STATION_BASALT_VENDOR", "").strip()
    vendor_dir = Path(vendor_override) if vendor_override else (root / "vendor")
    extra_paths = [str(root)]
    if vendor_dir.is_dir():
        extra_paths.append(str(vendor_dir))
    elif (root / "vendor").is_dir():
        extra_paths.append(str(root / "vendor"))
    sys.path[:0] = extra_paths
    os.chdir(root)
    import psutil

    # Available-RAM threshold for locking the PLE table in RAM + resident CPU experts.
    # NVFP4 legacy: ~39 GiB; calibrated NVFP4 (IQ4_NL PLE): ~32 GiB; MXFP8 (Q8_0 PLE + spilled experts): ~48 GiB.
    skip_ple = os.environ.pop("AI_STATION_BASALT_SKIP_PLE", "").strip() == "1"
    dense_model = os.environ.pop("AI_STATION_BASALT_DENSE", "").strip() == "1"
    commit_aware = os.environ.pop("AI_STATION_BASALT_COMMIT_AWARE", "").strip() == "1"
    raw_min = os.environ.pop("AI_STATION_BASALT_RAM_MIN_GIB", "").strip()
    if dense_model:
        print("[station] Basalt dense model: VRAM resident + host-staged vision", flush=True)
    elif skip_ple:
        print("[station] Basalt expert tier: auto (VRAM hot cache + host RAM homes)", flush=True)
        # Legacy Basalt 0.7.3-loop1 can over-commit when Windows pagefile is small; loop2+ handles
        # WDDM host-VMM pin budgets natively without forcing experts to SSD or breaking copies-only mode.
        if os.name == "nt" and not commit_aware and "--ram-reserve-mib" not in sys.argv:
            try:
                import ctypes
                class _MEMSTAT(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]
                ms = _MEMSTAT(dwLength=ctypes.sizeof(_MEMSTAT))
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    avail_phys_mib = ms.ullAvailPhys // (1024 * 1024)
                    avail_commit_mib = ms.ullAvailPageFile // (1024 * 1024)
                    need_mib = int(float(raw_min) * 1024) if raw_min else 168 * 1024
                    if avail_commit_mib < need_mib and avail_phys_mib > avail_commit_mib:
                        gap_mib = avail_phys_mib - avail_commit_mib
                        reserve_mib = max(4096, gap_mib + 12288)
                        sys.argv.extend(["--ram-reserve-mib", str(reserve_mib)])
                        print(
                            f"[station] Windows commit limit ({avail_commit_mib / 1024:.1f} GiB free vs "
                            f"{avail_phys_mib / 1024:.1f} GiB free RAM): applying --ram-reserve-mib {reserve_mib} "
                            "(free WSL/commit or enlarge pagefile for 100% RAM-resident experts)",
                            flush=True,
                        )
            except Exception:
                pass
    else:
        try:
            ram_min_gib = float(raw_min) if raw_min else 48.0
        except ValueError:
            ram_min_gib = 48.0
        use_ram = memory == "ram" or (memory == "auto" and psutil.virtual_memory().available >= ram_min_gib * 2**30)
        sys.argv.extend(["--ple-io", "ram" if use_ram else "direct"])
        if use_ram:
            sys.argv.append("--resident-experts")
        print("[station] Basalt embedding placement:", "system RAM" if use_ram else "SSD", flush=True)
    if os.environ.pop("AI_STATION_BASALT_FREE_TOOLS", "") == "1":
        try:
            drop_tool_grammar()
        except (ImportError, AttributeError) as exc:
            print(f"[station] Could not turn off the tool grammar: {exc}", flush=True)
    key = os.environ.pop("AI_STATION_BASALT_API_KEY", "") or os.environ.pop("QWEN_STATION_BASALT_API_KEY", "")
    if key:
        sys.argv.extend(["--api-key", key])
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
