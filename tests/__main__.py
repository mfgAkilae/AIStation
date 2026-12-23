"""Run every test module in its own process: `python -m tests [-j N] [--no-skips] [module ...]`."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module: str) -> tuple[str, int, float, str, list[str]]:
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", f"tests.{module}"],
        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    count = re.search(r"^Ran (\d+) tests? in ", proc.stdout, re.MULTILINE)
    # A module without tests passes silently on Python 3.10, so it counts as a failure here.
    ran = int(count.group(1)) if count and proc.returncode == 0 else 0
    skipped = re.findall(r"\.\.\. skipped (['\"])(.*)\1$", proc.stdout, re.MULTILINE)
    # Verbose mode is only needed for the skip reasons.
    output = re.sub(r"^.*\.\.\. ok\n", "", proc.stdout, flags=re.MULTILINE)
    return module, ran, time.monotonic() - started, output, [reason for _, reason in skipped]


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tests", description=__doc__)
    parser.add_argument("modules", nargs="*", help="Module names such as test_vram. Default: all of them.")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--no-skips", action="store_true", help="Fail when a test is skipped.")
    args = parser.parse_args()
    # Large modules first: they take longest, so none of them starts last.
    files = sorted(Path(__file__).parent.glob("test_*.py"), key=lambda p: -p.stat().st_size)
    modules = args.modules or [p.stem for p in files]
    # A console with a legacy code page cannot print every character of a failure report.
    sys.stdout.reconfigure(errors="replace")
    started, total, failed, skips = time.monotonic(), 0, [], Counter()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for job in as_completed([pool.submit(run, name) for name in modules]):
            module, ran, seconds, output, skipped = job.result()
            total += ran
            skips.update(skipped)
            ok = ran and not (skipped and args.no_skips)
            note = f"  ({len(skipped)} skipped)" if skipped else ""
            print(f"{'ok  ' if ok else 'FAIL'} {seconds:6.1f}s {ran:4d} {module}{note}", flush=True)
            if not ok:
                failed.append(module)
                print(output, flush=True)
    for reason, count in skips.most_common():
        print(f"skipped {count}: {reason}")
    print(f"{total} tests in {len(modules)} modules, {time.monotonic() - started:.1f}s")
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
