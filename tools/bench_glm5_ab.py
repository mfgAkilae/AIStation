#!/usr/bin/env python3
"""A/B benchmark runner for GLM-Steam-320B-A18B-v2 (glm5next) on Basalt.

Compares installed Basalt runtimes (e.g. 0.7.3-loop2 vs 0.9.0-loop1), NVFP4 vs EXL3 3.14bpw
packs, speculation depths (--spec 0/2/3), lossy routing (--route-tail-skip 0/7/6,
--route-prior 0/0.05/0.1), and context caps (--max-context 32768/65536/131072) using
`basalt-bench.exe -o json`.

Refuses to run (unless --force) if GPU 0 has less than --min-free-mib free VRAM so an
already-running server (e.g. llama-server.exe in AI Station) is never disrupted.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_RUNTIMES = {
    "0.7.3-loop2": Path(r"E:\AIStation\engine\basalt-0.7.3-loop2"),
    "0.9.0-loop1": Path(r"E:\AIStation\engine\basalt-0.9.0-loop1"),
    "0.9.0-loop2": Path(r"E:\AIStation\engine\basalt-0.9.0-loop2"),
}
DEFAULT_PACKS = {
    "nvfp4": Path(r"E:\AI\llm\TheDrummer\GLM-Steam-320B-A18B-v2-NVFP4.basalt"),
    "exl3": Path(r"E:\AI\llm\TheDrummer\GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.basalt"),
    "exl3-hybrid": Path(r"E:\AI\llm\TheDrummer\GLM-Steam-320B-A18B-v2-EXL3-hybrid-3.14-2.0.basalt"),
}
DEFAULT_PROFILE = Path(r"E:\AI\llm\TheDrummer\GLM-Steam-320B-A18B-v2-NVFP4.prof")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    runtime: str
    pack: str
    spec: int
    tail_skip: int = 0
    route_prior: float = 0.0
    max_context: int = 65536
    prefill: str = "4096,16384"
    decode: str = "conv,prose"
    extra: tuple[str, ...] = ()


def build_matrix(preset: str) -> list[Case]:
    if preset == "quick":
        return [
            Case("073_nvfp4_exact_s3", "0.7.3-loop2", "nvfp4", spec=3, prefill="4096,16384", decode="conv,prose"),
            Case("090_nvfp4_exact_s0", "0.9.0-loop1", "nvfp4", spec=0, prefill="4096,16384", decode="conv,prose"),
            Case("090_nvfp4_exact_s3", "0.9.0-loop1", "nvfp4", spec=3, prefill="4096,16384", decode="conv,prose"),
            Case("090_nvfp4_ts7_s3", "0.9.0-loop1", "nvfp4", spec=3, tail_skip=7, prefill="16384", decode="conv,prose"),
            Case("090_exl3_exact_s3", "0.9.0-loop1", "exl3", spec=3, prefill="4096,16384", decode="conv,prose"),
            Case("090l2_exl3_exact_s3", "0.9.0-loop2", "exl3", spec=3, prefill="4096,16384", decode="conv,prose"),
            Case("090l2_exl3_hybrid_s3", "0.9.0-loop2", "exl3-hybrid", spec=3, prefill="4096,16384", decode="conv,prose"),
        ]
    return [
        Case("073_nvfp4_exact_s0", "0.7.3-loop2", "nvfp4", spec=0, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("073_nvfp4_exact_s3", "0.7.3-loop2", "nvfp4", spec=3, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("073_nvfp4_ctx128k_s3", "0.7.3-loop2", "nvfp4", spec=3, max_context=131072, prefill="16384,32768", decode="conv,prose"),
        Case("090_nvfp4_exact_s0", "0.9.0-loop1", "nvfp4", spec=0, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("090_nvfp4_exact_s2", "0.9.0-loop1", "nvfp4", spec=2, prefill="16384", decode="conv,struct,prose"),
        Case("090_nvfp4_exact_s3", "0.9.0-loop1", "nvfp4", spec=3, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("090_nvfp4_ctx32k_s3", "0.9.0-loop1", "nvfp4", spec=3, max_context=32768, prefill="16384", decode="conv,prose"),
        Case("090_nvfp4_ctx128k_s3", "0.9.0-loop1", "nvfp4", spec=3, max_context=131072, prefill="16384,32768", decode="conv,prose"),
        Case("090_nvfp4_ts7_s3", "0.9.0-loop1", "nvfp4", spec=3, tail_skip=7, prefill="16384", decode="conv,struct,prose"),
        Case("090_nvfp4_ts6_s3", "0.9.0-loop1", "nvfp4", spec=3, tail_skip=6, prefill="16384", decode="conv,struct,prose"),
        Case("090_nvfp4_rp005_s3", "0.9.0-loop1", "nvfp4", spec=3, route_prior=0.05, prefill="16384", decode="conv,struct,prose"),
        Case("090_nvfp4_rp010_s3", "0.9.0-loop1", "nvfp4", spec=3, route_prior=0.10, prefill="16384", decode="conv,struct,prose"),
        Case("090_nvfp4_ts7_rp005_s3", "0.9.0-loop1", "nvfp4", spec=3, tail_skip=7, route_prior=0.05, prefill="16384", decode="conv,struct,prose"),
        Case("090_exl3_exact_s0", "0.9.0-loop1", "exl3", spec=0, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("090_exl3_exact_s3", "0.9.0-loop1", "exl3", spec=3, prefill="4096,8192,16384,32768", decode="conv,struct,prose"),
        Case("090_exl3_ts7_s3", "0.9.0-loop1", "exl3", spec=3, tail_skip=7, prefill="16384", decode="conv,struct,prose"),
        Case("090_exl3_rp005_s3", "0.9.0-loop1", "exl3", spec=3, route_prior=0.05, prefill="16384", decode="conv,struct,prose"),
        Case("090l2_exl3_exact_s0", "0.9.0-loop2", "exl3", spec=0, prefill="4096,16384", decode="conv,struct,prose"),
        Case("090l2_exl3_exact_s3", "0.9.0-loop2", "exl3", spec=3, prefill="4096,16384", decode="conv,struct,prose"),
        Case("090l2_exl3_hybrid_s0", "0.9.0-loop2", "exl3-hybrid", spec=0, prefill="4096,16384", decode="conv,struct,prose"),
        Case("090l2_exl3_hybrid_s3", "0.9.0-loop2", "exl3-hybrid", spec=3, prefill="4096,16384", decode="conv,struct,prose"),
    ]


def query_gpu_free_mib(gpu_index: int = 0) -> tuple[str, float, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        if not out:
            return None
        name, free_s, total_s = [p.strip() for p in out.splitlines()[0].split(",", 2)]
        return name, float(free_s), float(total_s)
    except Exception:
        return None


def resolve_bench_bin(rt: Path) -> Path:
    return rt / "bin" / ("basalt-bench.exe" if os.name == "nt" else "basalt-bench")


def resolve_engine_bin(rt: Path) -> Path:
    return rt / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")


def resolve_profile(pack: Path, rt: Path, explicit: Path | None) -> Path | None:
    cands = [
        explicit,
        pack.with_suffix(".prof"),
        DEFAULT_PROFILE,
        rt / "data" / "profiles" / "glm-steam-320b-45x288.prof",
    ]
    for cand in cands:
        if cand is not None and cand.is_file() and cand.stat().st_size >= 24:
            return cand
    return None


def extract_metrics(payload: dict) -> dict[str, float]:
    """Extract decode/prefill tok/s from basalt-bench JSON output."""
    out: dict[str, float] = {}
    if not isinstance(payload, dict):
        return out
    summary = payload.get("summary")
    if isinstance(summary, list):
        for item in summary:
            if not isinstance(item, dict):
                continue
            label = str(item.get("test") or item.get("name") or "").strip()
            val = item.get("tok_s_mean")
            if label and isinstance(val, (int, float)):
                out[label] = float(val)
        if out:
            return out
    for key in ("decode", "prefill", "fixtures", "results"):
        val = payload.get(key)
        if isinstance(val, list):
            for item in val:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("test") or item.get("name") or "").strip()
                if not label:
                    continue
                for field in ("tok_s", "engine_tok_s", "mean_tps", "tokens_per_s"):
                    if isinstance(item.get(field), (int, float)):
                        out[label] = float(item[field])
                        break
    return out


def format_markdown(rows: list[dict]) -> str:
    metric_keys: list[str] = []
    for r in rows:
        for k in r.get("metrics", {}):
            if k not in metric_keys:
                metric_keys.append(k)
    headers = ["Case", "Runtime", "Pack", "Spec", "TS", "Prior", "Ctx", "Status", "Wall(s)", *metric_keys]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        c = r["case"]
        vals = [
            c["name"],
            c["runtime"],
            c["pack"],
            str(c["spec"]),
            str(c["tail_skip"]),
            f"{c['route_prior']:g}" if c["route_prior"] else "0",
            str(c["max_context"]),
            r["status"],
            f"{r.get('wall_s', 0.0):.1f}",
        ]
        for k in metric_keys:
            mv = r.get("metrics", {}).get(k)
            vals.append(f"{mv:.2f}" if isinstance(mv, (int, float)) else "-")
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A/B benchmark GLM-Steam-320B on Basalt.")
    ap.add_argument("--preset", choices=("quick", "full"), default="quick")
    ap.add_argument("--only", default="", help="Regex matching case names to run")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index (default 0)")
    ap.add_argument("--min-free-mib", type=float, default=28_000.0, help="Abort unless GPU has this many MiB free")
    ap.add_argument("--force", action="store_true", help="Skip free VRAM safety check")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    ap.add_argument("--seed", type=int, default=1, help="Sampling seed for basalt-bench")
    ap.add_argument("--reps", type=int, default=1, help="Repetitions (-r)")
    ap.add_argument("--vram-reserve-mib", type=int, default=None, help="Override --vram-reserve-mib (default: 512 for 0.9.0-loop2, 1920 otherwise)")
    ap.add_argument("--rt-073", type=Path, default=DEFAULT_RUNTIMES["0.7.3-loop2"])
    ap.add_argument("--rt-090", type=Path, default=DEFAULT_RUNTIMES["0.9.0-loop1"])
    ap.add_argument("--rt-090-loop2", type=Path, default=DEFAULT_RUNTIMES["0.9.0-loop2"])
    ap.add_argument("--pack-nvfp4", type=Path, default=DEFAULT_PACKS["nvfp4"])
    ap.add_argument("--pack-exl3", type=Path, default=DEFAULT_PACKS["exl3"])
    ap.add_argument("--pack-exl3-hybrid", type=Path, default=DEFAULT_PACKS["exl3-hybrid"])
    ap.add_argument("--profile", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(r"E:\dev\basalt-patches\bench-results"))
    args = ap.parse_args(argv)

    runtimes = {"0.7.3-loop2": args.rt_073, "0.9.0-loop1": args.rt_090, "0.9.0-loop2": args.rt_090_loop2}
    packs = {"nvfp4": args.pack_nvfp4, "exl3": args.pack_exl3, "exl3-hybrid": args.pack_exl3_hybrid}
    cases = build_matrix(args.preset)
    if args.only:
        rx = re.compile(args.only)
        cases = [c for c in cases if rx.search(c.name)]
    if not cases:
        print("No benchmark cases selected.", file=sys.stderr)
        return 2

    gpu_info = query_gpu_free_mib(args.gpu)
    if gpu_info is not None:
        gname, free_mib, total_mib = gpu_info
        print(f"GPU {args.gpu}: {gname} ({free_mib:.0f} / {total_mib:.0f} MiB free)")
        if not args.dry_run and not args.force and free_mib < args.min_free_mib:
            print(
                f"ABORT: GPU {args.gpu} only has {free_mib:.0f} MiB free (< {args.min_free_mib:.0f} MiB required). "
                "Stop the running model in AI Station (or pass --force) and retry.",
                file=sys.stderr,
            )
            return 1
    elif not args.dry_run and not args.force:
        print("WARNING: nvidia-smi unavailable; skipping VRAM check.", file=sys.stderr)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / f"glm5-{args.preset}-{stamp}"
    rows: list[dict] = []

    for c in cases:
        rt = runtimes[c.runtime]
        pack = packs[c.pack]
        bench = resolve_bench_bin(rt)
        eng = resolve_engine_bin(rt)
        if not bench.is_file() or not eng.is_file():
            msg = f"skip (missing runtime: {rt})"
            print(f"[{c.name}] {msg}")
            rows.append({"case": dataclasses.asdict(c), "status": msg, "metrics": {}})
            continue
        if not pack.is_file():
            msg = f"skip (missing pack: {pack})"
            print(f"[{c.name}] {msg}")
            rows.append({"case": dataclasses.asdict(c), "status": msg, "metrics": {}})
            continue

        reserve_mib = args.vram_reserve_mib if args.vram_reserve_mib is not None else (512 if c.runtime == "0.9.0-loop2" else 1920)
        engine_args = [
            "--max-context", str(c.max_context),
            "--spec", str(c.spec),
            "--vram-reserve-mib", str(reserve_mib),
        ]
        prof = resolve_profile(pack, rt, args.profile)
        if prof is not None:
            engine_args.extend(["--expert-profile", str(prof)])
        if c.tail_skip in (6, 7):
            engine_args.extend(["--route-tail-skip", str(c.tail_skip)])
        if c.route_prior > 0.0:
            engine_args.extend(["--route-prior", f"{c.route_prior:g}"])
        engine_args.extend(c.extra)

        log_dir = run_dir / "logs" / c.name
        fixtures = rt / "data" / "bench" / "glm5-next"
        cmd = [
            str(bench),
            "--engine", str(eng),
            "--model", str(pack),
            "--gpu", "0",
            *(("--fixtures", str(fixtures)) if fixtures.is_dir() else ()),
            "-t", c.decode,
            "-p", c.prefill,
            "-r", str(args.reps),
            "--seed", str(args.seed),
            "-o", "json",
            "--logs", str(log_dir),
            "--",
            *engine_args,
        ]
        if args.dry_run:
            print(f"[{c.name}] " + subprocess.list2cmdline(cmd))
            continue

        log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[{c.name}] running ...", flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        wall = time.monotonic() - t0
        (log_dir / "stdout.json").write_text(proc.stdout or "", encoding="utf-8")
        (log_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        payload = {}
        metrics: dict[str, float] = {}
        status = f"rc={proc.returncode}"
        if proc.returncode == 0:
            try:
                payload = json.loads(proc.stdout)
                metrics = extract_metrics(payload)
                status = "ok"
            except json.JSONDecodeError as exc:
                status = f"bad-json: {exc}"
        rows.append({
            "case": dataclasses.asdict(c),
            "cmd": cmd,
            "status": status,
            "wall_s": round(wall, 2),
            "metrics": metrics,
            "raw": payload,
        })
        print(f"[{c.name}] {status} in {wall:.1f}s {metrics}", flush=True)

    if args.dry_run:
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    summary_json = run_dir / "summary.json"
    summary_md = run_dir / "summary.md"
    summary_json.write_text(json.dumps({"gpu": gpu_info, "preset": args.preset, "rows": rows}, indent=2), encoding="utf-8")
    md = format_markdown(rows)
    summary_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved: {summary_json}\nSaved: {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
