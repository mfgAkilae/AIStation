"""Start the installed Basalt server with its own dependencies."""
import os
from pathlib import Path
import runpy
import sys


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
    raw_min = os.environ.pop("AI_STATION_BASALT_RAM_MIN_GIB", "").strip()
    try:
        ram_min_gib = float(raw_min) if raw_min else 48.0
    except ValueError:
        ram_min_gib = 48.0
    use_ram = memory == "ram" or (memory == "auto" and psutil.virtual_memory().available >= ram_min_gib * 2**30)
    sys.argv.extend(["--ple-io", "ram" if use_ram else "direct"])
    if use_ram:
        sys.argv.append("--resident-experts")
    print("[station] Basalt embedding placement:", "system RAM" if use_ram else "SSD", flush=True)
    key = os.environ.pop("AI_STATION_BASALT_API_KEY", "") or os.environ.pop("QWEN_STATION_BASALT_API_KEY", "")
    if key:
        sys.argv.extend(["--api-key", key])
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
