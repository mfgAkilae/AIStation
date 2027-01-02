"""Tests for Strata Qwen4-35B-A3B engine (AMD HIP RDNA2/3/4/Halo & NVIDIA CUDA), planning, provisioning, telemetry & UI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from ai_station import app, autotune, catalog, clients, hardware, metrics, model_pool, provision, settings as settings_mod, supervisor as sup_mod, vram
from ai_station.config import Config, is_rx9070_16gb
from ai_station.engines import llamacpp as llamacpp_engine, qwen4 as qwen4_engine, runtime_store, strata as strata_engine, strata_runner
from ai_station.setup import SetupManager
from ai_station.weight_cache import WeightCache
from tests.isolation import isolated_env

RX_6800_XT_DESKTOP_3GB = {
    "index": 0,
    "name": "AMD Radeon RX 6800 XT",
    "vendor": "amd",
    "mem_total": 16368.0,
    "mem_used": 3056.0,
    "mem_free": 13312.0,  # 13.0 GiB free (~3 GB desktop VRAM taken)
}
RX_6800_XT_DESKTOP_2GB = {
    "index": 0,
    "name": "AMD Radeon RX 6800 XT",
    "vendor": "amd",
    "mem_total": 16368.0,
    "mem_used": 2032.0,
    "mem_free": 14336.0,  # 14.0 GiB free (~2 GB desktop VRAM taken)
}


def _http_req(url: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read().decode("utf-8")
        finally:
            exc.close()


class _FakeExactFiles:
    """Create 1-byte stub files while reporting exact multi-GB st_size via Path.stat (0 disk bloat on NTFS/CI)."""

    def __init__(self) -> None:
        self._sizes: dict[str, int] = {}
        self._patcher = None

    def touch(self, path: Path, size: int) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
        key = os.path.normcase(os.path.realpath(str(path)))
        self._sizes[key] = int(size)
        return path

    def __enter__(self) -> "_FakeExactFiles":
        orig_stat = Path.stat
        sizes = self._sizes

        def _fake_stat(p: Path, *args, **kwargs):
            st = orig_stat(p, *args, **kwargs)
            key = os.path.normcase(os.path.realpath(str(p)))
            if key in sizes:
                vals = list(st)
                vals[6] = sizes[key]  # st_size
                return os.stat_result(vals)
            return st

        self._patcher = mock.patch.object(Path, "stat", _fake_stat)
        self._patcher.start()
        return self

    def __exit__(self, *args) -> bool:
        if self._patcher is not None:
            self._patcher.stop()
        return False


def _create_fake_strata_install(
    work_dir: Path,
    models_dir: Path,
    pkg: dict,
    *,
    fake_files: _FakeExactFiles,
    build_id: str = "qwen4-strata-compact",
    ple_kind: str = "q4",
    include_mtp: bool = True,
    include_loop: bool = False,
    include_vision: bool = False,
    sibling_root: Path | None = None,
) -> dict[str, Path]:
    """Populate minimal fake Strata Control, shape engine, and 1-byte exact-size model stubs."""
    if sibling_root is not None:
        ctrl = sibling_root / "terminal" / strata_engine.control_version(pkg)
        comp = sibling_root / "components"
        eng = comp / "shapes" / strata_engine.SHAPE / "engine" / strata_engine._package_tag(pkg)
        mdir = sibling_root / "models" / "qwen4-35b-a3b"
    else:
        ctrl = work_dir / "engine" / f"strata-control-{strata_engine.control_version(pkg)}"
        comp = strata_engine.components_root(work_dir)
        eng = strata_engine.engine_install_dir(work_dir, pkg)
        mdir = models_dir / strata_engine.MODEL_DIR

    (ctrl / "serve").mkdir(parents=True, exist_ok=True)
    (ctrl / "strata_control").mkdir(parents=True, exist_ok=True)
    (ctrl / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    (ctrl / "strata_control" / "qwen4_family.py").write_text("# stub\n", encoding="utf-8")
    py = strata_engine.control_python(ctrl)
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"stub-py")

    eng.mkdir(parents=True, exist_ok=True)
    # NVIDIA stands for an install from before the main engine. AMD needs the main engine and its converted files.
    is_hip = pkg["backend"] == "hip"
    exe_name = strata_engine.main_engine_exe_name() if is_hip else strata_engine.engine_exe_name()
    (eng / exe_name).write_bytes(b"stub-exe")
    if is_hip:
        (eng / strata_engine.vision_exe_names()[0]).write_bytes(b"stub-exe")
        paths = strata_engine.main_tier_paths(mdir, strata_engine.BUILDS[build_id]["build"])
        for path in (paths["gguf"], paths["profile"], paths["pack"] / "native_experts.txt",
                     paths["pack"] / ".strata-q4s-pack-fixed", paths["mtp_rt"] / "dense.bin",
                     paths["mtp_rt"] / "dense.txt", paths["mtp_rt"] / "experts.txt",
                     *(paths["pack"] / "tokenizer" / name
                       for name in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    (eng / "engine-component.json").write_text(json.dumps({"version": pkg["version"]}), encoding="utf-8")

    mdir.mkdir(parents=True, exist_ok=True)

    pack_name = strata_engine.BUILDS[build_id]["file"]
    fake_files.touch(mdir / pack_name, strata_engine.FILES[pack_name][1])
    ple_name = strata_engine.PLE_FILES[ple_kind]
    fake_files.touch(mdir / ple_name, strata_engine.FILES[ple_name][1])
    for tname, (_, tsize, _) in strata_engine.TOKENIZER_FILES.items():
        fake_files.touch(mdir / "tokenizer" / tname, tsize)
    if include_mtp:
        fake_files.touch(mdir / strata_engine.MTP_FILE, strata_engine.FILES[strata_engine.MTP_FILE][1])
    if include_loop:
        fake_files.touch(mdir / strata_engine.LOOP_FILE, strata_engine.FILES[strata_engine.LOOP_FILE][1])
    if include_vision:
        fake_files.touch(mdir / strata_engine.VISION_FILE, strata_engine.FILES[strata_engine.VISION_FILE][1])
        if is_hip:  # Only converted when Vision is on.
            paths["mmproj"].parent.mkdir(parents=True, exist_ok=True)
            paths["mmproj"].write_bytes(b"x")

    return {"control": ctrl, "engine": eng, "comp": comp, "models": mdir}


class StrataEngineTests(unittest.TestCase):
    def test_pinned_hashes_and_urls_are_valid(self) -> None:
        sha_re = re.compile(r"^[0-9a-f]{64}$")
        for version, assets in strata_engine.CONTROL_ASSETS.items():
            self.assertIn(version, strata_engine.CONTROL_RELEASES)
            for plat, (asset, size, sha) in assets.items():
                self.assertIn(f"{version}-{plat}", asset)
                self.assertGreater(size, 1_000_000)
                self.assertRegex(sha, sha_re)
        for key, pkg in strata_engine.ENGINE_PACKAGES.items():
            self.assertIn(strata_engine.control_version(pkg), strata_engine.CONTROL_ASSETS, key)
            self.assertIn(f"-{pkg['version']}-{pkg['platform_tag']}-{pkg['backend']}", pkg["asset"], key)
            self.assertTrue(pkg["url"].endswith("/" + pkg["asset"]), key)
        for key, pkg in strata_engine.ENGINE_PACKAGES.items():
            self.assertTrue(pkg["url"].startswith("https://github.com/Niko1221/Strata/"), key)
            self.assertGreater(pkg["size"], 50_000_000)
            self.assertRegex(pkg["sha256"], sha_re)
        for fname, (remote, size, sha) in strata_engine.FILES.items():
            self.assertTrue(remote, fname)
            self.assertGreater(size, 100_000_000)
            self.assertRegex(sha, sha_re)
        for fname, (remote, size, sha) in strata_engine.TOKENIZER_FILES.items():
            self.assertTrue(remote.startswith("tokenizer/"), fname)
            self.assertGreater(size, 100)
            self.assertRegex(sha, sha_re)

    def test_gpu_target_detection_across_amd_nvidia_and_unsupported(self) -> None:
        cases = [
            ({"name": "AMD Radeon RX 6800 XT", "vendor": "amd"}, "windows", ("hip", "rdna2")),
            ({"name": "AMD Radeon RX 6800 XT", "vendor": "amd"}, "linux", ("hip", "rx6000")),
            ({"name": "AMD Radeon RX 6900 XT", "vendor": "amd"}, "windows", ("hip", "rdna2")),
            ({"name": "AMD Radeon RX 6700 XT", "vendor": "amd"}, "linux", ("hip", "rx6000")),
            ({"name": "AMD Radeon RX 7900 XTX", "vendor": "amd"}, "windows", ("hip", "rdna3")),
            ({"name": "AMD Radeon RX 7900 XTX", "vendor": "amd"}, "linux", ("hip", "rx7900")),
            ({"name": "AMD Radeon 8060S Graphics", "vendor": "amd"}, "windows", ("hip", "rdna3")),
            ({"name": "AMD Radeon 8060S Graphics", "vendor": "amd"}, "linux", ("hip", "halo")),
            ({"name": "AMD Radeon RX 9070 XT", "vendor": "amd"}, "windows", ("hip", "rx9070")),
            ({"name": "AMD Radeon RX 9070XT", "vendor": "amd"}, "linux", ("hip", "rx9070")),
            ({"name": "AMD Radeon AI PRO R9700", "vendor": "amd"}, "linux", ("hip", "rx9070")),
            ({"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia"}, "windows", ("cuda", "cuda13")),
            ({"name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia"}, "linux", ("cuda", "cuda13")),
            ({"name": "NVIDIA GeForce GTX 1080 Ti", "vendor": "nvidia"}, "windows", ("cuda", "cuda12")),
            ({"name": "NVIDIA Tesla V100", "vendor": "nvidia"}, "linux", ("cuda", "cuda12")),
        ]
        for card, plat, expected in cases:
            self.assertEqual(strata_engine.detect_engine_target(card, plat), expected, (card["name"], plat))
            pkg = strata_engine.select_engine_package(card, plat)
            self.assertIsNotNone(pkg)

        unsupported = [
            {"name": "Intel(R) Arc(TM) A770 Graphics", "vendor": "intel"},
            {"name": "AMD Radeon 780M Graphics", "vendor": "amd"},
            {"name": "AMD Radeon 890M Graphics", "vendor": "amd"},
            {"name": "AMD Radeon RX 5700 XT", "vendor": "amd"},
            None,
        ]
        for card in unsupported:
            self.assertIsNone(strata_engine.detect_engine_target(card, "windows"), card)
            self.assertIsNone(strata_engine.select_engine_package(card, "linux"), card)
            self.assertTrue(strata_engine.unsupported_card_reason(card))

    def test_rx6800xt_with_2_to_3gb_desktop_vram_planning(self) -> None:
        # 13 GiB free (~3 GB desktop taken), 32 GiB RAM -> Balanced auto targets 256K + K8V4 with >=70% GPU experts
        p_compact_3gb = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            avail_ram_gib=24.0,
            plat="windows",
        )
        self.assertTrue(p_compact_3gb["ok"])
        self.assertEqual(p_compact_3gb["context"], 262_144)
        self.assertEqual(p_compact_3gb["kv_k"], "k8v4")
        self.assertTrue(p_compact_3gb["kv_downgraded"])
        self.assertEqual(p_compact_3gb["strata_backend"], "hip")
        self.assertEqual(p_compact_3gb["strata_variant"], "rdna2")
        self.assertEqual(p_compact_3gb["strata_vram_reserve_mib"], 768)
        # On >= 28 GiB RAM (32 GB Radeon PC), auto PLE prefers Q8_0 (~6% less drift, 0 GiB VRAM)
        self.assertEqual(p_compact_3gb["strata_ple"], "q8")
        self.assertEqual(p_compact_3gb["spec_type"], "mtp")
        self.assertEqual(p_compact_3gb["strata_route"], "main")
        self.assertGreaterEqual(p_compact_3gb["strata_expert_gpu_pct"], 70)
        for slots in (2, 4):
            p_slots = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact", slots=slots), "qwen4-strata-compact", RX_6800_XT_DESKTOP_3GB,
                host_ram_gib=32.0, avail_ram_gib=24.0, plat="windows",
            )
            self.assertTrue(p_slots["ok"], slots)
            self.assertEqual((p_slots["strata_route"], p_slots["slots"]), ("main", slots))
        desc_3gb = vram.describe_plan(p_compact_3gb)
        self.assertIn("256K ctx", desc_3gb)
        self.assertIn("spec: mtp", desc_3gb)
        self.assertIn("GPU experts", desc_3gb)

        # Max Context mode: 512K on 32 GB RAM, 1M on 64 GB RAM (auto Q4_0 KV)
        p_max_32 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", autotune_mode="max_context"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertTrue(p_max_32["ok"])
        self.assertEqual(p_max_32["context"], 524_288)
        self.assertEqual(p_max_32["kv_k"], "q4_0")
        self.assertGreaterEqual(p_max_32["strata_expert_gpu_pct"], 55)

        p_max_64 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", autotune_mode="max_context"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=64.0,
            plat="windows",
        )
        self.assertTrue(p_max_64["ok"])
        self.assertEqual(p_max_64["context"], 1_048_576)
        self.assertEqual(p_max_64["kv_k"], "q4_0")

        # Max Speed mode: 64K + 512 MiB reserve -> >= 95% GPU experts!
        p_speed = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", autotune_mode="max_speed"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertTrue(p_speed["ok"])
        self.assertEqual(p_speed["context"], 65_536)
        self.assertEqual(p_speed["strata_vram_reserve_mib"], 512)
        self.assertGreaterEqual(p_speed["strata_expert_gpu_pct"], 95)

        # Hard VRAM guard rejects explicit 1M + INT8 on 13 GiB free, but accepts 1M + Q4_0
        p_1m_int8 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", context_size=1_048_576, strata_kv="int8"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertFalse(p_1m_int8["ok"])
        self.assertIn("Q4_0", p_1m_int8["error"])

        p_1m_q4 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", context_size=1_048_576, strata_kv="q4_0"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertTrue(p_1m_q4["ok"])
        self.assertEqual(p_1m_q4["context"], 1_048_576)

        # 14 GiB free (~2 GB desktop taken) at 64K ctx -> 768 MiB reserve fits 100% resident in VRAM with full INT8 KV!
        p_compact_2gb_64k = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", context_size=65_536),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_2GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertTrue(p_compact_2gb_64k["ok"])
        self.assertEqual(p_compact_2gb_64k["strata_vram_reserve_mib"], 768)
        self.assertEqual(p_compact_2gb_64k["strata_placement"], "resident")
        self.assertEqual(p_compact_2gb_64k["strata_expert_gpu_pct"], 100)
        self.assertEqual(p_compact_2gb_64k["kv_k"], "int8")
        self.assertIn("100% VRAM", vram.describe_plan(p_compact_2gb_64k))

        # Balanced on RX 6800 XT (13 GiB free) with 48 GiB RAM -> Hybrid GPU + RAM
        p_bal_48 = strata_engine.plan_strata(
            Config(model="qwen4-strata-balanced"),
            "qwen4-strata-balanced",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=48.0,
            avail_ram_gib=38.0,
            plat="windows",
        )
        self.assertTrue(p_bal_48["ok"])
        self.assertEqual(p_bal_48["strata_placement"], "hybrid")
        self.assertGreater(p_bal_48["strata_expert_gpu_pct"], 30)
        self.assertLess(p_bal_48["strata_expert_gpu_pct"], 80)

        # Balanced on RX 6800 XT with only 24 GiB RAM -> SSD streaming warning
        p_bal_24 = strata_engine.plan_strata(
            Config(model="qwen4-strata-balanced"),
            "qwen4-strata-balanced",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=24.0,
            plat="windows",
        )
        self.assertTrue(p_bal_24["ok"])
        self.assertEqual(p_bal_24["strata_placement"], "drive")
        self.assertTrue(any("SSD" in w for w in p_bal_24["warnings"]))

        # Tight RAM (< 28 GiB, e.g. 24 GiB) falls back to Q4 PLE automatically
        self.assertEqual(p_bal_24["strata_ple"], "q4")

        # 64 GiB RAM -> auto PLE uses Q8_0
        p_64 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=64.0,
            plat="windows",
        )
        self.assertEqual(p_64["strata_ple"], "q8")

        # On-disk PLE reuse: if PLE-Q4 is already on disk, auto reuses it even on 32 GiB RAM (zero surprise download)
        with isolated_env() as tmp_root, _FakeExactFiles() as ff:
            q4_path = tmp_root / "models" / strata_engine.MODEL_DIR / strata_engine.PLE_FILES["q4"]
            ff.touch(q4_path, strata_engine.FILES[strata_engine.PLE_FILES["q4"]][1])
            p_reuse_q4 = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact"),
                "qwen4-strata-compact",
                RX_6800_XT_DESKTOP_3GB,
                host_ram_gib=32.0,
                own_models_dir=tmp_root / "models",
                plat="windows",
            )
            self.assertEqual(p_reuse_q4["strata_ple"], "q4")
            self.assertTrue(any("Reusing Q4 PLE" in n for n in p_reuse_q4["notes"]))

        # On-disk PLE reuse: if PLE-Q8_0 is already present, auto reuses it even on 24 GiB RAM
        with isolated_env() as tmp_root, _FakeExactFiles() as ff:
            q8_path = tmp_root / "models" / strata_engine.MODEL_DIR / strata_engine.PLE_FILES["q8"]
            ff.touch(q8_path, strata_engine.FILES[strata_engine.PLE_FILES["q8"]][1])
            p_reuse = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact"),
                "qwen4-strata-compact",
                RX_6800_XT_DESKTOP_3GB,
                host_ram_gib=24.0,
                own_models_dir=tmp_root / "models",
                plat="windows",
            )
            self.assertEqual(p_reuse["strata_ple"], "q8")
            self.assertTrue(any("Reusing Q8_0 PLE" in n for n in p_reuse["notes"]))

        # FP8 KV is CUDA-only -> downgraded to INT8 on AMD HIP with warning
        p_fp8 = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", strata_kv="fp8"),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertEqual(p_fp8["kv_k"], "int8")
        self.assertTrue(p_fp8["kv_downgraded"])
        self.assertTrue(any("CUDA-only" in w for w in p_fp8["warnings"]))

        # Loop T=2 disables MTP and caps slots to 1
        p_loop = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", strata_loop="t2", spec_enabled=True, slots=4),
            "qwen4-strata-compact",
            RX_6800_XT_DESKTOP_3GB,
            host_ram_gib=32.0,
            plat="windows",
        )
        self.assertEqual(p_loop["slots"], 1)
        self.assertEqual(p_loop["spec_type"], "none")
        self.assertEqual(p_loop["strata_loop"], "t2")
        self.assertEqual(p_loop["strata_route"], "main")

        # Tiny free VRAM (< 5 GiB) rejected honestly
        tiny = dict(RX_6800_XT_DESKTOP_3GB, mem_free=4096.0)
        p_tiny = strata_engine.plan_strata(Config(model="qwen4-strata-compact"), "qwen4-strata-compact", tiny, plat="windows")
        self.assertFalse(p_tiny["ok"])

    def test_command_builder_and_launch_spec_for_amd_hip_and_cuda(self) -> None:
        with isolated_env() as root, _FakeExactFiles() as ff:
            work = root / "work"
            models = root / "models"
            plat = strata_engine.current_platform()
            hip_pkg = strata_engine.select_engine_package(RX_6800_XT_DESKTOP_3GB, plat)
            assert hip_pkg is not None
            _create_fake_strata_install(
                work, models, hip_pkg, fake_files=ff, include_mtp=True, include_loop=True, include_vision=True,
            )

            cfg = Config(
                model="qwen4-strata-compact",
                storage_dir=str(work),
                models_dir=str(models),
                api_key="strata-secret-key",
                slots=2,
                main_first=True,
                vision=True,
                idle_unload_minutes=15,
                strata_vram_reserve_mib=1024,
            )
            launch = sup_mod.build_launch_spec(
                cfg, "qwen4-strata-compact", "vulkan", RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0,
            )
            self.assertTrue(launch["ok"], launch.get("error"))
            self.assertEqual(launch["engine"], "strata")
            self.assertEqual(launch["api_model_id"], "qwen4-35b-a3b-compact")
            rc = launch["run_config"]
            cmd = launch["cmd"]
            env = launch["env"]

            # API key is passed only via environment, never on CLI
            self.assertEqual(env.get("AI_STATION_STRATA_API_KEY"), "strata-secret-key")
            self.assertNotIn("strata-secret-key", " ".join(cmd))
            self.assertIn("--idle-unload", cmd)
            self.assertIn("900", cmd)

            # Main engine flags. Strata Control turns "parallel" into --batch.
            args = rc["args"]
            self.assertEqual(Path(rc["exe"]).name, strata_engine.main_engine_exe_name())
            for flag in ("--pack", "--native", "--ple-gguf", "--max-context", "--kv", "--vision"):
                self.assertIn(flag, args)
            self.assertEqual(args[args.index("--vram-reserve-mib") + 1], "1024")
            for old_flag in ("--model", "--max-ctx", "--vram-reserve", "--parallel", "--ram-reserve-mib"):
                self.assertNotIn(old_flag, args)
            self.assertEqual(rc["parallel"], 2)
            self.assertFalse(rc["vision"]["gpu"])

            # AMD HIP omits --device and HIP_VISIBLE_DEVICES so strata-device auto-skips Ryzen iGPU
            self.assertNotIn("--device", args)
            self.assertNotIn("HIP_VISIBLE_DEVICES", env)
            self.assertTrue(env.get("STRATA_COMPONENTS_DIR"))
            self.assertFalse(rc["open_browser"])
            self.assertEqual(rc["qwen4_mtp_mode"], "on")
            self.assertTrue(rc["qwen4_mtp"].replace("\\", "/").endswith("/main/compact/mtp/rt"))
            self.assertEqual(rc["aliases"], ["qwen4-35b-a3b-compact-subagent"])
            self.assertTrue(rc["tokenizer"].replace("\\", "/").endswith("/main/compact/pack/tokenizer"))

            # The pool gets a private run configuration and plans against measured free VRAM.
            from ai_station import model_pool
            route = model_pool.Route(cfg.model, (2,))
            worker = model_pool.worker_config(cfg, route, root)
            card = dict(RX_6800_XT_DESKTOP_3GB, index=2, strata_hip_cards=1)
            with mock.patch.object(hardware, "host_memory_gib", return_value=(32, 24)):
                prepared = model_pool.prepare(worker, route, None, model_pool.placement(route, 512, {2: card}), 512)
            self.assertNotIn("HIP_VISIBLE_DEVICES", prepared["env"])
            self.assertIn(str(worker._pool_run_config_path.resolve()), prepared["cmd"])
            self.assertNotIn("--idle-unload", prepared["cmd"])
            self.assertIn(Path(prepared["assets"]["ple_path"]), model_pool.weight_paths(prepared["assets"]))

            # Loop T=2 disables MTP and runs one request at a time
            cfg_loop = Config(
                model="qwen4-strata-compact",
                storage_dir=str(work),
                models_dir=str(models),
                strata_loop="t2",
                slots=4,
            )
            launch_loop = sup_mod.build_launch_spec(
                cfg_loop, "qwen4-strata-compact", "vulkan", RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0,
            )
            self.assertTrue(launch_loop["ok"], launch_loop.get("error"))
            rc_loop = launch_loop["run_config"]
            self.assertTrue(rc_loop["qwen4_loop"].endswith(strata_engine.LOOP_FILE))
            self.assertTrue(rc_loop["loop_direct_t1"])
            self.assertIs(rc_loop["mtp"], False)
            self.assertNotIn("qwen4_mtp", rc_loop)
            self.assertNotIn("parallel", rc_loop)
            self.assertEqual(Path(rc_loop["exe"]).name, strata_engine.main_engine_exe_name())

            # NVIDIA CUDA sets --device 0 and CUDA_VISIBLE_DEVICES
            rtx4090 = {"index": 1, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 23000.0}
            cuda_pkg = strata_engine.select_engine_package(rtx4090, plat)
            assert cuda_pkg is not None
            _create_fake_strata_install(work, models, cuda_pkg, fake_files=ff, build_id="qwen4-strata-balanced", ple_kind="q4")
            cfg_nv = Config(model="qwen4-strata-balanced", storage_dir=str(work), models_dir=str(models), strata_kv="fp8")
            launch_nv = sup_mod.build_launch_spec(cfg_nv, "qwen4-strata-balanced", "cuda", rtx4090, host_ram_gib=32.0)
            self.assertTrue(launch_nv["ok"], launch_nv.get("error"))
            self.assertEqual(launch_nv["env"].get("CUDA_VISIBLE_DEVICES"), "1")
            self.assertEqual(launch_nv["run_config"]["args"][launch_nv["run_config"]["args"].index("--device") + 1], "0")
            self.assertEqual(launch_nv["run_config"]["args"][launch_nv["run_config"]["args"].index("--kv") + 1], "fp8")

    def test_provision_zero_copy_sibling_reuse_and_missing_bytes(self) -> None:
        with isolated_env() as root, _FakeExactFiles() as ff:
            work = root / "work"
            models = root / "models"
            plat = strata_engine.current_platform()
            pkg = strata_engine.select_engine_package(RX_6800_XT_DESKTOP_3GB, plat)
            assert pkg is not None
            cfg = Config(model="qwen4-strata-compact", storage_dir=str(work), models_dir=str(models))

            # Clean install: reports missing Control + Engine + Compact + PLE-Q4 + Tokenizer + MTP
            st0 = provision.check_installation(cfg, "qwen4-strata-compact", "vulkan", card=RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
            self.assertFalse(st0["ready"])
            self.assertFalse(st0["engine_ready"])
            self.assertFalse(st0["weights_ready"])
            self.assertGreater(st0["missing_gb"], 23.0)

            # Populate sibling Strata installation via STRATA_DATA_DIR -> zero-copy reuse!
            sib = root / "Strata"
            _create_fake_strata_install(work, models, pkg, fake_files=ff, sibling_root=sib)
            with mock.patch.dict(os.environ, {"STRATA_DATA_DIR": str(sib)}):
                st1 = provision.check_installation(
                    cfg, "qwen4-strata-compact", "vulkan", card=RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0,
                )
            self.assertTrue(st1["ready"])
            self.assertTrue(st1["engine_ready"])
            self.assertTrue(st1["weights_ready"])
            self.assertEqual(st1["missing_bytes"], 0)
            self.assertIn("Strata", st1["reused_from"])

    def test_amd_install_from_an_older_release_says_what_it_needs(self) -> None:
        with isolated_env() as root, _FakeExactFiles() as fake:
            card = dict(RX_6800_XT_DESKTOP_2GB, backend="hip")
            cfg = Config(storage_dir=str(root / "work"), scan_dirs=[], model="qwen4-strata-compact")
            library = cfg.scan_library()
            pkg = strata_engine.select_engine_package(card)
            made = _create_fake_strata_install(
                cfg.resolved_work_dir(), cfg.resolved_models_dir(), pkg, fake_files=fake)

            def routes() -> list[str]:
                return list(model_pool.installed_routes(cfg, library, {0: card}))

            def needs() -> str:
                return provision.setup_needed(provision.check_installation(
                    cfg, "qwen4-strata-compact", "hip", library, card=card, host_ram_gib=64.0))

            self.assertEqual((routes(), needs()), (["qwen4-strata-compact"], ""))
            # Up to 2.6.1 AMD ran the engine from Strata 0.2.33, which is numbered 0.1.83, and had no converted files.
            component = made["engine"] / "engine-component.json"
            component.write_text(json.dumps({"version": "0.1.83"}), encoding="utf-8")
            converted = strata_engine.main_tier_paths(made["models"], "Compact")["gguf"]
            converted.unlink()
            self.assertEqual(routes(), [])
            self.assertRegex(needs(), r"^a \d\.\d GB download and a conversion on this PC$")
            for name in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-compact-subagent", "qwen4-strata-compact"):
                code, message = model_pool.explain_missing(cfg, library, {0: card}, name)
                self.assertEqual(code, "model_not_ready")
                self.assertIn("Strata Compact needs a ", message)
            setup = SetupManager(cfg)
            self.assertEqual(setup.check("qwen4-strata-compact", "hip", library, card=card)["upgrade"], needs())
            component.write_text(json.dumps({"version": pkg["version"]}), encoding="utf-8")
            self.assertEqual(needs(), "a conversion on this PC")
            converted.write_bytes(b"x")
            self.assertEqual((routes(), needs()), (["qwen4-strata-compact"], ""))
            self.assertEqual(setup.check("qwen4-strata-compact", "hip", library, card=card)["upgrade"], "")

    def test_radeon_beside_another_amd_adapter_starts_strata(self) -> None:
        igpu = {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "mem_total": 512.0, "mem_used": 100.0, "mem_free": 412.0}
        mid = "qwen4-strata-compact"
        with isolated_env() as root, _FakeExactFiles() as fake:
            cfg = Config(storage_dir=str(root / "work"), config_path=str(root / "station.json"), scan_dirs=[], model=mid,
                         check_updates=False, open_window=False, register_clients=False)
            pkg = strata_engine.select_engine_package(RX_6800_XT_DESKTOP_2GB)
            made = _create_fake_strata_install(cfg.resolved_work_dir(), cfg.resolved_models_dir(), pkg, fake_files=fake)
            # The engine updates page installed a newer pair, as on the PC that reported this.
            update = runtime_store.directory(cfg.resolved_work_dir(), strata_engine.update_key(pkg)) / ("0.1.93-0.1.93-" + "a" * 12)
            shutil.copytree(made["control"], update / "control")
            shutil.copytree(made["engine"], update / "shape")
            (update / "shape" / "engine-component.json").write_text(json.dumps({"version": "0.1.93"}), encoding="utf-8")
            runtime_store.save(cfg.resolved_work_dir(), strata_engine.update_key(pkg), {"active": update.name})

            other = dict(RX_6800_XT_DESKTOP_2GB, name="AMD Radeon RX 7900 XTX", mem_total=24560.0, mem_free=22000.0)
            listing = ("device 0: AMD Radeon RX 7900 XTX\n  arch gfx1100, 24.0 GiB, wave32\n"
                       "device 1: AMD Radeon RX 6800 XT\n  arch gfx1030, 16.0 GiB, wave32\n")
            for label, names, device in (("igpu first", [igpu, RX_6800_XT_DESKTOP_2GB], None),
                                         ("igpu second", [RX_6800_XT_DESKTOP_2GB, igpu], None),
                                         ("listed twice by Windows", [RX_6800_XT_DESKTOP_2GB, RX_6800_XT_DESKTOP_2GB], "1"),
                                         ("two usable cards", [RX_6800_XT_DESKTOP_2GB, other], "1")):
                with self.subTest(label):
                    rows = [dict(row, index=i) for i, row in enumerate(names)]
                    card = next(row for row in rows if row["name"] == RX_6800_XT_DESKTOP_2GB["name"])
                    station = app.Station(cfg)
                    self.addCleanup(station.shutdown)
                    station.gpu_monitor.all_gpus, station.gpu_monitor.latest = rows, card
                    with (mock.patch.object(hardware, "pool_gpus", return_value=rows),
                          mock.patch.object(hardware, "host_memory_gib", return_value=(64, 48)),
                          mock.patch.object(strata_engine.subprocess, "run", return_value=mock.Mock(stdout=listing)),
                          mock.patch.object(station, "current_card", return_value=card)):
                        pool = model_pool.Pool(cfg, {"automatic": True}, root, allow_empty=True)
                        self.addCleanup(pool.close)
                        station.desktop_pool.pool = pool
                        with mock.patch.object(pool, "start_async", return_value=("starting", None, [])) as start:
                            ok, message = station.start_model(mid)
                        station.desktop_pool.pool = None
                        self.assertEqual(station.setup.state, "done")
                        self.assertTrue(ok and start.called, message)
                        # Whatever amount is free, the plan has to pass, and Strata has to choose the device itself.
                        for free in range(11000, 14400, 311):
                            route = model_pool.Route(mid, (card["index"],))
                            live = model_pool.pool_cards()
                            live[card["index"]]["mem_free"] = float(free)
                            launch = model_pool.prepare(model_pool.worker_config(cfg, route, root), route, None,
                                                        model_pool.placement(route, 512, live), 512)
                            self.assertEqual(launch["env"].get("HIP_VISIBLE_DEVICES"), device)
                            self.assertIn("0.1.93", launch["assets"]["engine_label"])

    def test_parking_keeps_only_files_the_next_load_reads(self) -> None:
        for vision in (False, True):
            with self.subTest(vision=vision), isolated_env() as root, _FakeExactFiles() as fake:
                cfg = Config(storage_dir=str(root / "work"), scan_dirs=[], model="qwen4-strata-compact", vision=vision)
                pkg = strata_engine.select_engine_package(RX_6800_XT_DESKTOP_2GB)
                _create_fake_strata_install(cfg.resolved_work_dir(), cfg.resolved_models_dir(), pkg, fake_files=fake,
                                            include_vision=vision)
                launch = sup_mod.build_launch_spec(cfg, cfg.model, "hip", RX_6800_XT_DESKTOP_2GB, host_ram_gib=32.0)
                self.assertTrue(launch["ok"], launch.get("error"))
                self.assertEqual(launch["plan"]["strata_ple_io"], "direct")
                table = Path(launch["assets"]["ple_path"])
                paths = model_pool.weight_paths(launch["assets"], launch["plan"])
                self.assertNotIn(table, paths)
                self.assertIn(table, model_pool.weight_paths(launch["assets"], {"strata_ple_io": "mmap"}))
                self.assertEqual(any(p.name == strata_engine.MAIN_VISION_GGUF for p in paths), vision)
                size, _ = WeightCache(16).measure(paths)
                self.assertGreaterEqual(size, strata_engine.BUILDS[cfg.model]["bytes"])
                with self.assertRaisesRegex(OSError, r"It needs 1\d\.\d GiB and the RAM Parking Limit is 8 GiB"):
                    WeightCache(8).measure(paths)

    def test_probe_api_and_adopt_external_for_strata(self) -> None:
        state = {"loaded": False}

        class FakeStrataHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                del format, args

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({
                        "status": "ok",
                        "service": "strata",
                        "version": "0.1.77",
                        "loaded": state["loaded"],
                    }).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "qwen4-35b-a3b-compact"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), FakeStrataHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with isolated_env():
                cfg = Config(api_host="127.0.0.1", api_port=srv.server_address[1])
                self.assertIsNone(sup_mod.probe_api(cfg, timeout=1.0, require_ready=True))
                state["loaded"] = True
                res = sup_mod.probe_api(cfg, timeout=1.0, require_ready=True)
                self.assertIsNotNone(res)
                self.assertEqual(res["models"], ["qwen4-35b-a3b-compact"])

                sup = sup_mod.Supervisor(cfg)
                self.assertTrue(sup.adopt_external())
                self.assertEqual(sup.engine, "strata")
                self.assertIn("Strata", sup.engine_label)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_metrics_tracker_ingest_strata_prometheus_json_and_slots(self) -> None:
        tr = metrics.Tracker()
        prom = """
vllm:num_requests_running{model_name="qwen4-35b-a3b-compact"} 1
vllm:num_requests_waiting{model_name="qwen4-35b-a3b-compact"} 0
vllm:kv_cache_usage_perc{model_name="qwen4-35b-a3b-compact"} 0.125
vllm:prompt_tokens_total{model_name="qwen4-35b-a3b-compact"} 40000
vllm:generation_tokens_total{model_name="qwen4-35b-a3b-compact"} 2400
vllm:request_success_total{model_name="qwen4-35b-a3b-compact"} 8
vllm:prefix_cache_queries_total{model_name="qwen4-35b-a3b-compact"} 40000
vllm:prefix_cache_hits_total{model_name="qwen4-35b-a3b-compact"} 32000
vllm:spec_decode_num_draft_tokens_total{model_name="qwen4-35b-a3b-compact"} 1000
vllm:spec_decode_num_accepted_tokens_total{model_name="qwen4-35b-a3b-compact"} 710
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-compact",le="0.5"} 3
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-compact",le="1.0"} 7
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-compact",le="2.5"} 8
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-compact",le="+Inf"} 8
vllm:time_to_first_token_seconds_sum{model_name="qwen4-35b-a3b-compact"} 6.4
vllm:time_to_first_token_seconds_count{model_name="qwen4-35b-a3b-compact"} 8
vllm:e2e_request_latency_seconds_sum{model_name="qwen4-35b-a3b-compact"} 32.0
vllm:e2e_request_latency_seconds_count{model_name="qwen4-35b-a3b-compact"} 8
vllm:inter_token_latency_seconds_sum{model_name="qwen4-35b-a3b-compact"} 24.0
vllm:inter_token_latency_seconds_count{model_name="qwen4-35b-a3b-compact"} 2400
strata:live_tok_s{model_name="qwen4-35b-a3b-compact"} 88.5
strata:live_prefill_tok_s_mean{model_name="qwen4-35b-a3b-compact"} 1250.0
strata:engine_max_context{model_name="qwen4-35b-a3b-compact"} 131072
strata:totals_prompt_seconds_total{model_name="qwen4-35b-a3b-compact"} 6.4
strata:totals_decode_seconds_total{model_name="qwen4-35b-a3b-compact"} 26.0
strata:last_hit_rate{model_name="qwen4-35b-a3b-compact"} 0.945
"""
        jmetrics = {
            "engine": {"version": "0.1.77", "backend": "hip", "kv": "k8v4", "max_context": 131072, "mtp_max": 2, "parallel": 1},
            "live": {"state": "generating", "tok_s": 88.5, "prefill_tok_s_mean": 1250.0, "running": 1, "queued": 0, "waiting": 0, "prompt_tokens": 16000, "generated": 384},
            "totals": {"requests": 8, "prompt_tokens": 40000, "reused": 32000, "output_tokens": 2400, "drafts_offered": 1000, "drafts_accepted": 710, "prompt_ms": 6400, "decode_ms": 26000},
            "hardware": {"gpu_util": 96.0, "gpu_temp": 68.0, "gpu_power": 235.0, "gpu_mem_used": 12 * 1024**3, "gpu_mem_total": 16 * 1024**3, "cpu": 18.0},
            "requests": [
                {
                    "id": "st_008",
                    "time": 1700000100.0,
                    "slot": 0,
                    "prompt_tokens": 5000,
                    "reused": 4000,
                    "output_tokens": 300,
                    "prompt_ms": 800.0,
                    "ttft_s": 0.82,
                    "decode_tok_s": 91.2,
                    "duration_s": 4.1,
                    "drafts_offered": 150,
                    "drafts_accepted": 108,
                    "draft_len": 2.44,
                    "hit_rate": 0.945,
                    "finish": "stop",
                }
            ],
        }
        tr.ingest_strata(prom, None, json_metrics=jmetrics, now=5000.0)
        snap = tr.snapshot()
        self.assertEqual(snap["engine"], "Strata")
        self.assertEqual(snap["live"]["activity"], "decode")
        self.assertEqual(snap["live"]["gen_tps"], 88.5)
        self.assertEqual(snap["totals"]["gen_tokens"], 2400)
        self.assertEqual(snap["totals"]["prefix_hit_rate_pct"], 80.0)
        self.assertEqual(snap["totals"]["accept_pct"], 71.0)
        self.assertEqual(snap["totals"]["ttft_avg_s"], 0.8)
        self.assertEqual(snap["totals"]["tpot_avg_ms"], 10.0)
        self.assertEqual(snap["engine_info"]["engine"], "Strata")
        self.assertEqual(snap["engine_info"]["kv_dtype"], "K8V4")
        self.assertEqual(snap["engine_info"]["expert_hit_rate_pct"], 94.5)
        self.assertEqual(snap["hardware_ext"]["gpu"]["temp"], 68.0)
        self.assertEqual(snap["hardware_ext"]["gpu"]["power"], 235.0)

    def test_hardware_recommendations_and_mock_http_strata_flow(self) -> None:
        # Hardware family picks for Qwen4 across AMD & NVIDIA tiers
        rec_6800 = hardware.recommend_for_hardware(RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
        self.assertEqual(rec_6800["model_id"], "qwen4-strata-compact")
        self.assertEqual(rec_6800["recommended_preset"], "qwen4_fast")
        self.assertEqual(rec_6800["family_picks"]["qwen4"], "qwen4-strata-compact")
        self.assertEqual(rec_6800["family_picks"]["inkling"], "iq3-dflash2")

        rx7900 = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "mem_total": 24576.0, "mem_free": 23000.0}
        rec_7900 = hardware.recommend_for_hardware(rx7900, host_ram_gib=64.0)
        self.assertEqual(rec_7900["family_picks"]["qwen4"], "qwen4-strata-balanced")

        r9700 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "vendor": "amd", "mem_total": 32768.0, "mem_free": 31000.0}
        rec_r9700 = hardware.recommend_for_hardware(r9700, host_ram_gib=64.0)
        self.assertEqual(rec_r9700["family_picks"]["qwen4"], "qwen4-strata-ultra")

        # Mock HTTP server: GPU switch -> RX 6800 XT -> Strata Compact + settings validation + HTML controls
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, html = _http_req(f"{base}/")
                self.assertEqual(code, 200)
                for ctrl_id in ("s_strata_kv", "s_strata_ple", "s_strata_loop", "s_strata_vram_reserve_mib"):
                    self.assertIn(ctrl_id, html)

                code, _ = _http_req(f"{base}/api/gpu", {"match": "6800 XT"})
                self.assertEqual(code, 200)

                code, sw_raw = _http_req(f"{base}/api/switch", {"model": "qwen4-strata-compact"})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(sw_raw)["ok"])
                time.sleep(1.2)
                _, st_raw = _http_req(f"{base}/api/state")
                st = json.loads(st_raw)
                self.assertEqual(st["server"]["state"], "running")
                self.assertEqual(st["server"]["engine"], "strata")
                self.assertEqual(st["metrics"]["engine"], "Strata")

                # Settings API accepts valid Strata values and rejects invalid ones
                code, _ = _http_req(
                    f"{base}/api/settings",
                    {"strata_kv": "k8v4", "strata_ple": "q4", "strata_loop": "t2", "strata_vram_reserve_mib": 1024, "restart": False},
                )
                self.assertEqual(code, 200)
                self.assertEqual(station.config.strata_kv, "k8v4")
                self.assertEqual(station.config.strata_vram_reserve_mib, 1024)

                for bad_patch in (
                    {"strata_kv": "bad"},
                    {"strata_ple": "q16"},
                    {"strata_loop": "t3"},
                    {"strata_vram_reserve_mib": -2},
                    {"strata_vram_reserve_mib": 99999},
                ):
                    code, _ = _http_req(f"{base}/api/settings", {**bad_patch, "restart": False})
                    self.assertEqual(code, 400, bad_patch)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_strata_opencode_budgets_and_context_changes(self) -> None:
        with isolated_env() as root:
            path = root / "opencode.json"
            cfg = Config(agents=["opencode"])
            key = "qwen4-35b-a3b-compact"
            old = {"limit": {"context": 32768, "output": 4096}, "variants": {"custom": {"temperature": 0.6}}}
            path.write_text(json.dumps({"provider": {"ai-station": {"models": {key: old}}},
                                        "compaction": {"buffer": "20%"}}), encoding="utf-8")

            def sync(context, model="qwen4-strata-compact"):
                result = clients.sync_agents(cfg, model, context, subagent_ctx=32768, opencode_file=path)
                self.assertTrue(result[0]["ok"], result)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["compaction"], {"buffer": "20%"})
                return data["provider"]["ai-station"]["models"]

            models = sync(262144)
            main = models[key]
            self.assertEqual(main["limit"], {"context": 262144, "input": 258048, "output": 32768})
            self.assertEqual(models[key + "-subagent"]["limit"],
                             {"context": 32768, "input": 28672, "output": 4096})
            self.assertEqual(main["variants"]["low"]["reasoning_budget_tokens"], 2048)
            self.assertEqual(main["variants"]["budget"]["reasoning_budget_tokens"], 4096)
            self.assertEqual(main["variants"]["custom"], old["variants"]["custom"])
            for name in ("high", "off", "xhigh"):
                self.assertNotIn("reasoning_budget_tokens", main["variants"][name])
            self.assertEqual(sync(262144), models)
            self.assertEqual(sync(131072)[key]["limit"], {"context": 131072, "input": 126976, "output": 16384})
            basalt = sync(262144, "qwen4-basalt")["qwen4-35b-a3b-basalt"]
            self.assertNotIn("input", basalt["limit"])
            self.assertNotIn("budget", basalt["variants"])
            self.assertNotIn("reasoning_budget_tokens", basalt["variants"]["low"])

    def test_strata_agent_sync_and_packaging_script(self) -> None:
        with isolated_env() as root:
            oc_file = root / "opencode.json"
            cfg = Config(agents=["opencode"], vision=True)
            res = clients.sync_agents(cfg, "qwen4-strata-compact", 131_072, opencode_file=oc_file)
            self.assertTrue(all(r["ok"] for r in res))
            oc = json.loads(oc_file.read_text(encoding="utf-8"))
            m = oc["provider"]["ai-station"]["models"]["qwen4-35b-a3b-compact"]
            self.assertEqual(list(m["variants"]), ["off", "low", "high", "xhigh", "budget"])

        build_ps1 = (Path(__file__).resolve().parent.parent / "build-exe.ps1").read_text(encoding="utf-8")
        self.assertIn("strata_runner.py", build_ps1)

    def test_hardware_autotune_across_gpus_engines_and_http_api(self) -> None:
        # 1. RX 6800 XT (13 GiB free, 32 GiB RAM) + Strata Compact across modes
        host_32 = {"ram_total_gib": 32.0, "ram_avail_gib": 24.0, "cpu_cores": 16}
        at_bal = autotune.compute_autotune(
            Config(model="qwen4-strata-compact"), "qwen4-strata-compact", RX_6800_XT_DESKTOP_3GB,
            host=host_32, mode="balanced", plat="windows",
        )
        self.assertTrue(at_bal["ok"])
        self.assertEqual(at_bal["patch"]["slots"], 1)
        self.assertFalse(at_bal["patch"]["vision"])
        self.assertEqual(at_bal["plan"]["context"], 262_144)
        self.assertGreaterEqual(at_bal["plan"]["strata_expert_gpu_pct"], 70)
        self.assertTrue(at_bal["reasons"])

        at_ctx = autotune.compute_autotune(
            Config(model="qwen4-strata-compact"), "qwen4-strata-compact", RX_6800_XT_DESKTOP_3GB,
            host=host_32, mode="max_context", plat="windows",
        )
        self.assertEqual(at_ctx["patch"]["strata_kv"], "q4_0")
        self.assertEqual(at_ctx["plan"]["context"], 524_288)

        at_spd = autotune.compute_autotune(
            Config(model="qwen4-strata-compact"), "qwen4-strata-compact", RX_6800_XT_DESKTOP_3GB,
            host=host_32, mode="max_speed", plat="windows",
        )
        self.assertEqual(at_spd["patch"]["strata_vram_reserve_mib"], 512)
        self.assertEqual(at_spd["plan"]["context"], 65_536)

        # 2. RTX 5090 + 128 GiB RAM + Basalt -> 4 slots in balanced, 1 slot + NVFP4 in max_speed
        # 2. RTX 5090 (32 GB Blackwell, 128 GiB RAM): Balanced preserves peak solo NVFP4 speed (1 slot)
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}
        host_128 = {"ram_total_gib": 128.0, "ram_avail_gib": 96.0, "cpu_cores": 24}
        at_5090 = autotune.compute_autotune(Config(model="qwen4-basalt"), "qwen4-basalt", rtx5090, host=host_128, mode="balanced", plat="windows")
        self.assertEqual(at_5090["patch"]["slots"], 1)
        self.assertFalse(at_5090["patch"]["main_first"])
        self.assertEqual(at_5090["plan"]["basalt_kv_effective"], "nvfp4")

        at_5090_spd = autotune.compute_autotune(Config(model="qwen4-basalt"), "qwen4-basalt", rtx5090, host=host_128, mode="max_speed", plat="windows")
        self.assertEqual(at_5090_spd["patch"]["slots"], 1)
        self.assertEqual(at_5090_spd["patch"]["basalt_kv"], "nvfp4")

        # 3. Multi-GPU NVIDIA: RTX 4090 + RTX 3080 Ti enables second_gpu automatically for Gemma 4 31B
        rtx4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 22500.0}
        rtx3080ti = {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11500.0}
        at_2gpu = autotune.compute_autotune(
            Config(model="gemma4-31b-q5xl-32g"), "gemma4-31b-q5xl-32g", rtx4090,
            host=host_128, all_gpus=[rtx4090, rtx3080ti], mode="balanced", plat="windows",
        )
        self.assertTrue(at_2gpu["patch"]["second_gpu"])
        self.assertTrue(at_2gpu["plan"]["split"])

        # 4. HTTP /api/autotune preview, apply, validation & dashboard UI controls
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, html = _http_req(f"{base}/")
                self.assertEqual(code, 200)
                self.assertIn("autotunePills", html)
                self.assertIn("btnApplyAutotune", html)

                _http_req(f"{base}/api/gpu", {"match": "6800 XT"})
                code, get_raw = _http_req(f"{base}/api/autotune")
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(get_raw)["ok"])

                code, post_raw = _http_req(
                    f"{base}/api/autotune",
                    {"model": "qwen4-strata-compact", "mode": "max_context", "apply": True, "restart": False},
                )
                self.assertEqual(code, 200)
                applied = json.loads(post_raw)
                self.assertTrue(applied["applied"])
                self.assertEqual(station.config.autotune_mode, "max_context")
                self.assertEqual(station.config.strata_kv, "q4_0")

                code_bad, _ = _http_req(f"{base}/api/autotune", {"mode": "turbo_invalid", "apply": False})
                self.assertEqual(code_bad, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_ista_gsq_rco_planning_commands_and_hashes_for_rtx5090_and_radeon(self) -> None:
        # 1. Verify pinned ISTA GGUF, DFlash-2 & llama.cpp b13171 CUDA/Vulkan SHA-256 digests
        sha_re = re.compile(r"^[0-9a-f]{64}$")
        self.assertRegex(qwen4_engine.ISTA_DFLASH2_SHA256, sha_re)
        self.assertGreater(qwen4_engine.ISTA_DFLASH2_SIZE, 200_000_000)
        for fname, (remote, size, sha) in qwen4_engine.ISTA_FILE_META.items():
            self.assertTrue(remote, fname)
            self.assertGreater(size, 500_000_000)
            self.assertRegex(sha, sha_re)
        for key, assets in qwen4_engine.ISTA_ASSETS.items():
            self.assertTrue(assets, key)
            for asset, sha in assets.items():
                self.assertRegex(sha, sha_re, asset)

        # 2. RTX 5090 (32 GB, ~30 GiB free):
        #    Balanced keeps fast 256K Q8_0 100% GPU with 8+ GiB WDDM headroom (zero PCIe spill!);
        #    Max Context stretches to full 1M with Q4_0 KV still 40/40 layers 100% GPU!
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}
        host_128 = {"ram_total_gib": 128.0, "ram_avail_gib": 96.0, "cpu_cores": 24}
        p_5090 = vram.plan_fit(Config(model="qwen4-ista-iq3xxs", slots=1), "qwen4-ista-iq3xxs", rtx5090, host_ram_gib=128.0)
        self.assertTrue(p_5090["ok"], p_5090.get("error"))
        self.assertEqual(p_5090["context"], 262_144)
        self.assertEqual(p_5090["cpu_layers"], 0)
        self.assertEqual(p_5090["gpu_expert_pct"], 100)
        self.assertEqual(p_5090["kv_k"], "q8_0")
        self.assertEqual(p_5090["runtime_backend"], "cuda")
        self.assertEqual(p_5090["spec_type"], "ngram-mod,draft-mtp")
        self.assertEqual(p_5090["draft_max"], 4)
        self.assertLessEqual(p_5090["needed_gib"], 22.5)

        # CUDA 100% GPU command enables GPU backend sampling, threads=4, poll=0, and avoids duplicate extra_args
        cfg_extra = Config(
            model="qwen4-ista-iq3xxs", slots=1,
            extra_args="--backend-sampling --samplers top_k;top_p;temperature --repeat-penalty 1.0 --threads 4 --poll 0",
        )
        cmd_5090, _ = qwen4_engine.build_command(
            cfg_extra, "qwen4-ista-iq3xxs", Path("llama-server.exe"), Path("M"),
            plan=p_5090, card=rtx5090, backend="cuda",
        )
        self.assertEqual(cmd_5090[cmd_5090.index("--spec-type") + 1], "ngram-mod,draft-mtp")
        self.assertEqual(cmd_5090[cmd_5090.index("--spec-draft-n-max") + 1], "4")
        self.assertEqual(cmd_5090.count("--backend-sampling"), 1)
        self.assertEqual(cmd_5090.count("--threads"), 1)
        self.assertEqual(cmd_5090.count("--poll"), 1)

        p_5090_1m = vram.plan_fit(
            Config(model="qwen4-ista-iq3xxs", autotune_mode="max_context", slots=1),
            "qwen4-ista-iq3xxs", rtx5090, host_ram_gib=128.0,
        )
        self.assertTrue(p_5090_1m["ok"], p_5090_1m.get("error"))
        self.assertEqual(p_5090_1m["context"], 1_048_576)
        self.assertEqual(p_5090_1m["cpu_layers"], 0)
        self.assertEqual(p_5090_1m["kv_k"], "q4_0")
        self.assertLessEqual(p_5090_1m["needed_gib"], 27.5)

        at_5090 = autotune.compute_autotune(Config(model="qwen4-ista-iq3xxs"), "qwen4-ista-iq3xxs", rtx5090, host=host_128, mode="balanced")
        self.assertEqual(at_5090["patch"]["slots"], 1)
        self.assertFalse(at_5090["patch"]["main_first"])
        self.assertFalse(at_5090["patch"]["vision"])
        self.assertEqual(at_5090["plan"]["cpu_layers"], 0)
        self.assertEqual(at_5090["plan"]["context"], 262_144)

        # 3. AMD Radeon RX 6800 XT (16 GB, 13 GiB free, 32 GiB RAM): ISTA IQ3_XXS & IQ2_S run via b13171 Vulkan + DFlash-2!
        p_rad_iq3 = vram.plan_fit(Config(model="qwen4-ista-iq3xxs"), "qwen4-ista-iq3xxs", RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
        self.assertTrue(p_rad_iq3["ok"], p_rad_iq3.get("error"))
        self.assertEqual(p_rad_iq3["runtime_backend"], "vulkan")
        # Balanced takes 128K at 13 GiB free and leaves WDDM headroom so 3 GiB desktop + engine stays off the 96% cliff
        self.assertEqual(p_rad_iq3["context"], 131_072)
        self.assertEqual(p_rad_iq3["kv_k"], "q4_0")
        self.assertGreaterEqual(p_rad_iq3["gpu_expert_pct"], 60)
        self.assertEqual(p_rad_iq3["spec_type"], "ngram-mod,draft-dflash2")

        p_rad_iq2 = vram.plan_fit(Config(model="qwen4-ista-iq2s"), "qwen4-ista-iq2s", RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
        self.assertTrue(p_rad_iq2["ok"], p_rad_iq2.get("error"))
        self.assertEqual(p_rad_iq2["runtime_backend"], "vulkan")
        # Stays at 128K with WDDM safety headroom instead of jumping to 256K or filling VRAM to 96%
        self.assertEqual(p_rad_iq2["context"], 131_072)
        self.assertGreaterEqual(p_rad_iq2["gpu_expert_pct"], 70)

        # AMD Radeon AI PRO R9700 (32 GB): 100% GPU resident on Vulkan (256K Balanced / 1M Max Context)!
        r9700 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "vendor": "amd", "mem_total": 32768.0, "mem_free": 31000.0}
        p_r9700 = vram.plan_fit(Config(model="qwen4-ista-iq3xxs", autotune_mode="max_context"), "qwen4-ista-iq3xxs", r9700, host_ram_gib=64.0)
        self.assertTrue(p_r9700["ok"])
        self.assertEqual(p_r9700["runtime_backend"], "vulkan")
        self.assertEqual(p_r9700["context"], 1_048_576)
        self.assertEqual(p_r9700["cpu_layers"], 0)

        # 4. 8 GB & 12 GB NVIDIA GPUs fit cleanly at 256K (and 512K+ on 12 GB in max_context without OOM)
        rtx3060 = {"index": 0, "name": "NVIDIA GeForce RTX 3060", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11500.0}
        p_3060_1m = vram.plan_fit(
            Config(model="qwen4-ista-iq3xxs", autotune_mode="max_context"), "qwen4-ista-iq3xxs", rtx3060, host_ram_gib=32.0,
        )
        self.assertTrue(p_3060_1m["ok"], p_3060_1m.get("error"))
        self.assertGreaterEqual(p_3060_1m["context"], 524_288)

        rtx4060 = {"index": 0, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "mem_total": 8192.0, "mem_free": 7400.0}
        p_4060 = vram.plan_fit(Config(model="qwen4-ista-iq2s"), "qwen4-ista-iq2s", rtx4060, host_ram_gib=32.0)
        self.assertTrue(p_4060["ok"], p_4060.get("error"))
        self.assertGreaterEqual(p_4060["context"], 131_072)

        # 5. End-to-end build_launch_spec on BOTH RTX 5090 (CUDA b13083) and RX 6800 XT (Vulkan b13083)
        with isolated_env() as root, _FakeExactFiles() as ff:
            work = root / "work"
            models = root / "models"
            exe = "llama-server.exe" if os.name == "nt" else "llama-server"
            for rt in ("cuda", "vulkan"):
                srv = work / "engine" / f"llama-{qwen4_engine.ISTA_BUILD}-{rt}" / exe
                srv.parent.mkdir(parents=True, exist_ok=True)
                srv.write_bytes(b"stub")
            mdir = models / qwen4_engine.ISTA_DIR
            for fname, (_, fsize, _) in qwen4_engine.ISTA_FILE_META.items():
                ff.touch(mdir / fname, fsize)

            cfg_5090 = Config(model="qwen4-ista-iq3xxs", storage_dir=str(work), models_dir=str(models), slots=1)
            launch_5090 = sup_mod.build_launch_spec(cfg_5090, "qwen4-ista-iq3xxs", "cuda", rtx5090, host_ram_gib=128.0)
            self.assertTrue(launch_5090["ok"], launch_5090.get("error"))
            cmd5 = launch_5090["cmd"]
            self.assertIn("--ple", cmd5)
            self.assertIn("--spec-type", cmd5)
            self.assertIn("ngram-mod,draft-mtp", cmd5)
            self.assertEqual(cmd5[cmd5.index("--spec-draft-n-max") + 1], "4")
            self.assertIn("--backend-sampling", cmd5)
            self.assertEqual(cmd5[cmd5.index("--threads") + 1], "4")
            self.assertEqual(cmd5[cmd5.index("--poll") + 1], "0")
            self.assertNotIn("-md", cmd5)  # MTP is embedded inside ISTA GGUF
            self.assertNotIn("--n-cpu-moe", cmd5)  # 40/40 layers on RTX 5090!
            self.assertIn("CUDA0", cmd5)
            self.assertEqual(cmd5[cmd5.index("--batch-size") + 1], "4096")
            self.assertEqual(cmd5[cmd5.index("--ubatch-size") + 1], "2048")
            self.assertEqual(cmd5[cmd5.index("--ctx-checkpoints") + 1], "4")
            self.assertEqual(cmd5[cmd5.index("--lazy-mode") + 1], "off")
            self.assertEqual(cmd5[cmd5.index("--load-mode") + 1], "none")
            self.assertEqual(launch_5090["env"].get("GGML_CUDA_PDL"), "1")
            self.assertEqual(launch_5090["env"].get("GGML_CUDA_GRAPH_OPT"), "1")

            cfg_rad = Config(model="qwen4-ista-iq3xxs", storage_dir=str(work), models_dir=str(models), slots=1)
            # Vulkan requires the 240 MB DFlash-2 drafter (CUDA above succeeded without it!)
            st_rad_missing = provision.check_installation(cfg_rad, "qwen4-ista-iq3xxs", "vulkan", card=RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
            self.assertFalse(st_rad_missing["ready"])
            self.assertEqual([m["name"] for m in st_rad_missing["missing"]], [qwen4_engine.ISTA_DFLASH2_Q4])
            ff.touch(mdir / qwen4_engine.ISTA_DFLASH2_Q4, qwen4_engine.ISTA_DFLASH2_SIZE)
            with mock.patch.object(qwen4_engine.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
                launch_rad = sup_mod.build_launch_spec(cfg_rad, "qwen4-ista-iq3xxs", "vulkan", RX_6800_XT_DESKTOP_3GB, host_ram_gib=32.0)
            self.assertTrue(launch_rad["ok"], launch_rad.get("error"))
            cmdr = launch_rad["cmd"]
            self.assertEqual(cmdr[cmdr.index("--lazy-mode") + 1], "on")
            self.assertEqual(cmdr[cmdr.index("--load-mode") + 1], "none")
            self.assertEqual(cmdr[cmdr.index("--spec-type") + 1], "ngram-mod,draft-dflash2")
            self.assertIn("-md", cmdr)
            self.assertIn("--ple", cmdr)
            self.assertIn("--n-cpu-moe", cmdr)
            self.assertIn("Vulkan0", cmdr)
            self.assertNotIn("CUDA0", cmdr)
            self.assertIn("q4_0", cmdr)
            if os.name == "nt":
                self.assertEqual(launch_rad["env"].get("VK_LOADER_LAYERS_DISABLE"), "~implicit~")

    def test_strata_runner_compiles_hf_tokenizer_and_supervisor_diagnoses_cli_error(self) -> None:
        runner_script = Path(__file__).resolve().parent.parent / "ai_station" / "engines" / "strata_runner.py"
        with isolated_env() as root:
            ctrl = root / "strata-control"
            (ctrl / "tools").mkdir(parents=True)
            (ctrl / "serve").mkdir(parents=True)
            (ctrl / "strata_control").mkdir(parents=True)
            (ctrl / "serve" / "__init__.py").write_text("", encoding="utf-8")
            (ctrl / "strata_control" / "__init__.py").write_text("", encoding="utf-8")
            (ctrl / "strata_control" / "qwen4_family.py").write_text('TOKENIZER_PRE = "qwen35"\n', encoding="utf-8")
            (ctrl / "tools" / "strata_tokenizer.py").write_text(
                "import json, pathlib\n"
                "def extract_hf(model_dir, out_dir, pre='gpt-4o', special_ids=None):\n"
                "    src = pathlib.Path(model_dir)\n"
                "    raw = json.loads((src / 'tokenizer.json').read_text(encoding='utf-8'))\n"
                "    assert raw['model']['type'] == 'BPE'\n"
                "    out = pathlib.Path(out_dir) / 'tokenizer'\n"
                "    out.mkdir(parents=True, exist_ok=True)\n"
                "    (out / 'vocab.json').write_text(json.dumps(raw['model']['vocab']), encoding='utf-8')\n"
                "    (out / 'merges.txt').write_text('a b\\n', encoding='utf-8')\n"
                "    (out / 'token_type.json').write_text('[1, 1]', encoding='utf-8')\n"
                "    (out / 'tokenizer.json').write_text(json.dumps({'pre': pre}), encoding='utf-8')\n"
                "    if (src / 'chat_template.jinja').is_file():\n"
                "        (out / 'chat_template.jinja').write_text((src / 'chat_template.jinja').read_text(encoding='utf-8'), encoding='utf-8')\n"
                "    return {'pre': pre}\n",
                encoding="utf-8",
            )
            marker = root / "server-ran.json"
            (ctrl / "serve" / "server.py").write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "cfg_path = Path(sys.argv[sys.argv.index('--config') + 1])\n"
                "cfg = json.loads(cfg_path.read_text(encoding='utf-8'))\n"
                "tpath = Path(cfg['tokenizer'])\n"
                "assert (tpath / 'vocab.json').is_file(), f'missing vocab.json in {tpath}'\n"
                "assert (tpath / 'merges.txt').is_file()\n"
                "assert (tpath / 'token_type.json').is_file()\n"
                "assert (tpath / 'chat_template.jinja').is_file()\n"
                "assert json.loads((tpath / 'tokenizer.json').read_text(encoding='utf-8'))['pre'] == 'qwen35'\n"
                "assert 'AI_STATION_STRATA_HF_TOKENIZER' not in os.environ\n"
                f"Path(r'{marker}').write_text(json.dumps({{'tokenizer': str(tpath)}}), encoding='utf-8')\n",
                encoding="utf-8",
            )

            # Raw HF tokenizer directory (exactly what AI Station downloads from Hugging Face)
            raw_tok = root / "models" / "Qwen4-35B-A3B-Strata" / "tokenizer"
            raw_tok.mkdir(parents=True)
            raw_hf_payload = json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]}})
            (raw_tok / "tokenizer.json").write_text(raw_hf_payload, encoding="utf-8")
            (raw_tok / "tokenizer_config.json").write_text('{"eos_token": "b"}', encoding="utf-8")
            (raw_tok / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            (raw_tok / "generation_config.json").write_text("{}", encoding="utf-8")

            # Case 1: Normal v1.1.3 launch (config points to strata-pack/tokenizer, env gives raw HF dir)
            compiled_tok = strata_engine.compiled_tokenizer_dir(raw_tok)
            cfg_path = root / "strata-run.json"
            cfg_path.write_text(json.dumps({"tokenizer": str(compiled_tok)}), encoding="utf-8")
            env = dict(os.environ, AI_STATION_STRATA_HF_TOKENIZER=str(raw_tok))
            res = subprocess.run(
                [sys.executable, "-B", "-u", str(runner_script), str(ctrl), str(cfg_path), "--port", "8003"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertTrue(marker.is_file())
            self.assertTrue(strata_engine.is_compiled_tokenizer_dir(compiled_tok))
            self.assertTrue((compiled_tok / "tokenizer_config.json").is_file())
            self.assertTrue((compiled_tok / "generation_config.json").is_file())
            # Raw HF tokenizer.json must remain untouched (not overwritten by Strata's small config)
            self.assertEqual((raw_tok / "tokenizer.json").read_text(encoding="utf-8"), raw_hf_payload)

            # Case 2: Legacy config pointing directly at raw HF dir compiles to sibling strata-pack & rewrites config
            marker.unlink()
            legacy_cfg = root / "strata-legacy.json"
            legacy_cfg.write_text(json.dumps({"tokenizer": str(raw_tok)}), encoding="utf-8")
            res2 = subprocess.run(
                [sys.executable, "-B", "-u", str(runner_script), str(ctrl), str(legacy_cfg), "--port", "8003"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr + "\n" + res2.stdout)
            updated = json.loads(legacy_cfg.read_text(encoding="utf-8"))
            self.assertEqual(Path(updated["tokenizer"]).resolve(), compiled_tok.resolve())
            self.assertEqual((raw_tok / "tokenizer.json").read_text(encoding="utf-8"), raw_hf_payload)

            # Case 3: Supervisor._diagnose extracts argparse / CLI error detail instead of hiding it behind exit code 2
            sup = sup_mod.Supervisor(Config())
            err, hint = sup._diagnose(
                2,
                [
                    "usage: server.py [-h] [--engine {mock,strata}] ...",
                    "server.py: error: the model's tokenizer is missing (C:\\m\\vocab.json); run setup again",
                ],
            )
            self.assertIn("tokenizer is missing", err)
            self.assertIn("vocab.json", hint)

    def test_qwen4_default_profiles_for_rx6800xt_rtx5090_and_http_preset_api(self) -> None:
        # 1. RX 6800 XT (14.2 GiB free, 31.9 GiB RAM): all 4 Qwen4 profiles match tuned recommendations
        rx6800_real = {
            "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16384.0, "mem_free": 14541.0, "mem_used": 1843.0,
        }
        host_32 = {"ram_total_gib": 31.9, "ram_avail_gib": 20.9, "cpu_cores": 24}
        profs_6800 = autotune.build_qwen4_profiles(Config(), rx6800_real, host=host_32, plat="windows")
        by_id = {p["id"]: p for p in profs_6800}
        self.assertEqual(list(by_id.keys()), list(autotune.QWEN4_DEFAULT_PROFILE_IDS))

        self.assertTrue(by_id["qwen4_fast"]["recommended"])
        self.assertEqual(by_id["qwen4_fast"]["model_id"], "qwen4-strata-compact")
        self.assertEqual(by_id["qwen4_fast"]["plan"]["strata_expert_gpu_pct"], 100)
        self.assertIn("100% VRAM", by_id["qwen4_fast"]["summary"])

        self.assertEqual(by_id["qwen4_balanced"]["model_id"], "qwen4-ista-iq2s")
        self.assertEqual(by_id["qwen4_balanced"]["plan"]["runtime_backend"], "vulkan")
        self.assertGreaterEqual(by_id["qwen4_balanced"]["plan"]["gpu_expert_pct"], 60)

        self.assertEqual(by_id["qwen4_precision"]["model_id"], "qwen4-ista-iq3xxs")
        self.assertEqual(by_id["qwen4_precision"]["plan"]["runtime_backend"], "vulkan")
        self.assertGreaterEqual(by_id["qwen4_precision"]["plan"]["gpu_expert_pct"], 50)

        self.assertEqual(by_id["qwen4_deep"]["model_id"], "qwen4-strata-compact")
        self.assertEqual(by_id["qwen4_deep"]["patch"]["strata_loop"], "t2")
        self.assertEqual(by_id["qwen4_deep"]["plan"]["strata_expert_gpu_pct"], 100)
        self.assertIn("Loop T=2", by_id["qwen4_deep"]["summary"])

        # 2. RTX 5090 (32 GB Blackwell, 128 GiB RAM): Speed (Solo Peak NVFP4) recommended, 2-slot Allrounder,
        #    Basalt 0.7.3 8-bit MXFP8 Precision (1M ctx, INT8 KV, DFlash-2), Basalt Loop T=2
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30200.0}
        host_128 = {"ram_total_gib": 128.0, "ram_avail_gib": 96.0, "cpu_cores": 24}
        profs_5090 = {p["id"]: p for p in autotune.build_qwen4_profiles(Config(), rtx5090, host=host_128, plat="windows")}
        self.assertTrue(profs_5090["qwen4_fast"]["recommended"])
        self.assertEqual(profs_5090["qwen4_fast"]["model_id"], "qwen4-basalt")
        self.assertEqual(profs_5090["qwen4_fast"]["patch"]["slots"], 1)
        self.assertEqual(profs_5090["qwen4_fast"]["patch"]["basalt_kv"], "nvfp4")
        self.assertEqual(profs_5090["qwen4_balanced"]["model_id"], "qwen4-basalt")
        self.assertEqual(profs_5090["qwen4_balanced"]["patch"]["slots"], 2)
        self.assertEqual(profs_5090["qwen4_precision"]["model_id"], "qwen4-basalt-mxfp8")
        self.assertEqual(profs_5090["qwen4_precision"]["patch"]["slots"], 1)
        self.assertEqual(profs_5090["qwen4_precision"]["plan"]["basalt_kv_effective"], "int8")
        self.assertEqual(profs_5090["qwen4_precision"]["plan"]["spec_type"], "mtp")
        self.assertEqual(profs_5090["qwen4_precision"]["plan"]["context"], 262_144)
        self.assertEqual(profs_5090["qwen4_deep"]["patch"]["basalt_loop"], "t2")

        # RTX 5090 with < 64 GiB RAM falls back cleanly to ISTA IQ3_XXS for Max Precision
        host_48 = {"ram_total_gib": 48.0, "ram_avail_gib": 36.0, "cpu_cores": 16}
        profs_5090_48 = {p["id"]: p for p in autotune.build_qwen4_profiles(Config(), rtx5090, host=host_48, plat="windows")}
        self.assertEqual(profs_5090_48["qwen4_precision"]["model_id"], "qwen4-ista-iq3xxs")
        self.assertEqual(profs_5090_48["qwen4_precision"]["plan"]["cpu_layers"], 0)
        self.assertEqual(profs_5090_48["qwen4_precision"]["plan"]["context"], 262_144)

        # 3. Fresh Station on RX 6800 XT defaults to Qwen4 Strata Compact + RX 6800 XT optimized Speed settings,
        #    and /api/presets + /api/preset switch profiles cleanly in 1 click!
        with isolated_env():
            cfg = Config(mock=True, gpu_match="6800 XT", station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            self.assertEqual(station.active_model_id, "qwen4-strata-compact")
            self.assertEqual(station.config.autotune_mode, "max_speed")
            self.assertEqual(station.config.slots, 1)
            self.assertFalse(station.config.vision)

            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, html = _http_req(f"{base}/")
                self.assertEqual(code, 200)
                self.assertIn("qwen4ProfilesPanel", html)
                self.assertIn("qwen4ProfilesGrid", html)

                code, pres_raw = _http_req(f"{base}/api/presets")
                self.assertEqual(code, 200)
                pres = json.loads(pres_raw)
                self.assertEqual(len(pres["qwen4_profiles"]), 4)

                code, ap_raw = _http_req(f"{base}/api/preset", {"preset": "qwen4_deep", "load": True})
                self.assertEqual(code, 200)
                ap = json.loads(ap_raw)
                self.assertTrue(ap["ok"])
                self.assertEqual(ap["model_id"], "qwen4-strata-compact")
                self.assertEqual(station.config.strata_loop, "t2")
                self.assertFalse(station.config.spec_enabled)

                code, ap2_raw = _http_req(f"{base}/api/preset", {"preset": "qwen4_precision", "load": False})
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(ap2_raw)["model_id"], "qwen4-ista-iq3xxs")
                self.assertEqual(station.active_model_id, "qwen4-ista-iq3xxs")

                code_bad, _ = _http_req(f"{base}/api/preset", {"preset": "nonexistent"})
                self.assertEqual(code_bad, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_rtx5090_autotune_preserves_peak_speed_across_all_engines(self) -> None:
        rtx5090 = {
            "index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
            "mem_total": 32607.0, "mem_free": 29500.0, "mem_used": 3107.0, "nvfp4": True,
        }
        sec_gpu = {
            "index": 1, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16384.0, "mem_free": 15000.0, "mem_used": 1384.0,
        }
        host_64 = {"ram_total_gib": 64.0, "ram_avail_gib": 48.0, "cpu_cores": 24}

        # 1. ISTA IQ2_S & IQ3_XXS Balanced: 1 slot, 256K Q8_0, 0 CPU layers, Vision off, >= 7 GiB WDDM headroom
        for mid in ("qwen4-ista-iq2s", "qwen4-ista-iq3xxs"):
            at = autotune.compute_autotune(Config(model=mid, vision=True), mid, rtx5090, host=host_64, mode="balanced", plat="windows")
            self.assertEqual(at["patch"]["slots"], 1, mid)
            self.assertFalse(at["patch"]["vision"], mid)
            self.assertEqual(at["plan"]["context"], 262_144, mid)
            self.assertEqual(at["plan"]["cpu_layers"], 0, mid)
            self.assertEqual(at["plan"]["kv_k"], "q8_0", mid)
            self.assertLessEqual(at["plan"]["needed_gib"], 22.0, mid)

        # 2. Legacy Qwen4 NVFP4 & Q4_K_M Balanced on 5090: throughput (0 CPU layers + MTP!), never 16-18 CPU offload!
        for mid in ("qwen4-nvfp4", "qwen4-q4"):
            at = autotune.compute_autotune(Config(model=mid), mid, rtx5090, host=host_64, mode="balanced", plat="windows")
            self.assertEqual(at["patch"]["qwen4_profile"], "throughput", mid)
            self.assertEqual(at["patch"]["slots"], 1, mid)
            self.assertEqual(at["plan"]["cpu_layers"], 0, mid)
            self.assertEqual(at["plan"]["spec_type"], "draft-mtp", mid)

        # 3. Basalt & q27 & Strata Balanced on 5090: 1 slot solo peak (no 4-slot INT8 downgrade or 2-slot spill!)
        at_basalt = autotune.compute_autotune(Config(model="qwen4-basalt"), "qwen4-basalt", rtx5090, host=host_64, mode="balanced", plat="windows")
        self.assertEqual(at_basalt["patch"]["slots"], 1)
        self.assertEqual(at_basalt["plan"]["basalt_kv_effective"], "nvfp4")

        at_q27 = autotune.compute_autotune(Config(model="qwen38-gittensor"), "qwen38-gittensor", rtx5090, host=host_64, mode="balanced", plat="windows")
        self.assertEqual(at_q27["patch"]["slots"], 1)
        self.assertEqual(at_q27["plan"]["context"], 262_144)

        at_strata = autotune.compute_autotune(Config(model="qwen4-strata-ultra"), "qwen4-strata-ultra", rtx5090, host=host_64, mode="balanced", plat="windows")
        self.assertEqual(at_strata["patch"]["slots"], 1)
        self.assertGreaterEqual(at_strata["plan"]["strata_expert_gpu_pct"], 85)

        # 4. Gemma 4 31B & Inkling 2 Mini on 5090 WITH a 2nd GPU present: NEVER PCIe-split when 5090 fits alone!
        for mid in ("gemma4-31b-q4xl-32g", "nvfp4-dflash2-32g"):
            at = autotune.compute_autotune(
                Config(model=mid), mid, rtx5090, host=host_64, all_gpus=[rtx5090, sec_gpu], mode="balanced", plat="windows",
            )
            self.assertEqual(at["patch"]["slots"], 1, mid)
            self.assertFalse(at["patch"]["second_gpu"], mid)
            self.assertFalse(at["plan"]["split"], mid)

    def test_qwen4_cuda_calibration_matches_all_measured_runs(self) -> None:
        """Predicted CUDA peak VRAM must never undershoot measured llama.cpp b13171-cuda runs and stay tight."""
        measured = [
            ("qwen4-ista-iq2s", 65_536, "q4_0", 0, False, 12_755),
            ("qwen4-ista-iq2s", 131_072, "q4_0", 0, False, 13_391),
            ("qwen4-ista-iq2s", 262_144, "q4_0", 0, False, 14_505),
            ("qwen4-ista-iq2s", 524_288, "q4_0", 0, False, 16_885),
            ("qwen4-ista-iq2s", 1_048_576, "q4_0", 0, False, 21_645),
            ("qwen4-ista-iq2s", 131_072, "q4_0", 0, True, 14_495),
            ("qwen4-ista-iq2s", 262_144, "q4_0", 0, True, 16_007),
            ("qwen4-ista-iq2s", 131_072, "q8_0", 0, True, 15_375),
            ("qwen4-ista-iq2s", 65_536, "q4_0", 11, False, 10_515),
            ("qwen4-ista-iq2s", 131_072, "q4_0", 14, False, 10_465),
            ("qwen4-ista-iq2s", 131_072, "q4_0", 19, True, 10_349),
            ("qwen4-ista-iq3xxs", 131_072, "q4_0", 0, True, 16_545),
            ("qwen4-ista-iq3xxs", 262_144, "q8_0", 0, True, 20_135),
            ("qwen4-ista-iq3xxs", 131_072, "q4_0", 19, False, 10_405),
            ("qwen4-ista-iq3xxs", 131_072, "q4_0", 23, True, 10_253),
        ]
        for mid, ctx, kv, ncm, mtp, meas in measured:
            pred = qwen4_engine.ista_cuda_peak_mib(mid, ctx, kv, kv, cpu_layers=ncm, mtp=mtp, slots=1)
            self.assertGreaterEqual(pred, meas, f"Undershoot on {mid} ctx={ctx} {kv} ncm={ncm} mtp={mtp}")
            self.assertLessEqual(pred - meas, 260.0, f"Overly pessimistic on {mid} ctx={ctx} {kv} ncm={ncm} mtp={mtp}")

    def test_rtx4070ti_12gb_qwen4_and_inkling_profiles_and_preset_api(self) -> None:
        """RTX 4070 Ti (12 GB VRAM) gets 4 calibrated Qwen4 profiles and 4 looped-aware Inkling 2 profiles."""
        host_32 = {"ram_total_gib": 32.0, "ram_avail_gib": 24.0, "cpu_cores": 16}
        loop_core = set(range(6, 18))

        for free_mib in (11_469.0, 10_752.0, 10_035.0):
            card = {
                "index": 0, "name": "NVIDIA GeForce RTX 4070 Ti", "vendor": "nvidia",
                "mem_total": 12_288.0, "mem_free": free_mib, "mem_used": 12_288.0 - free_mib,
                "mem_budget": 11_520.0,
            }
            q4_profs = {p["id"]: p for p in autotune.build_qwen4_profiles(Config(), card, host=host_32, plat="windows")}
            self.assertEqual(tuple(q4_profs.keys()), autotune.QWEN4_DEFAULT_PROFILE_IDS)
            for pid, p in q4_profs.items():
                self.assertTrue(p["ok"], f"{pid} failed at {free_mib} MiB free: {p['summary']}")
            self.assertEqual(q4_profs["qwen4_fast"]["model_id"], "qwen4-strata-compact")
            self.assertEqual(q4_profs["qwen4_balanced"]["model_id"], "qwen4-ista-iq2s")
            self.assertTrue(q4_profs["qwen4_balanced"]["recommended"])
            self.assertEqual(q4_profs["qwen4_balanced"]["plan"]["spec_type"], "ngram-mod")
            self.assertEqual(q4_profs["qwen4_balanced"]["plan"]["context"], 131_072)
            self.assertGreaterEqual(q4_profs["qwen4_balanced"]["plan"]["gpu_expert_pct"], 50)
            self.assertNotIn("DFlash-2", q4_profs["qwen4_balanced"]["detail"])
            self.assertEqual(q4_profs["qwen4_precision"]["model_id"], "qwen4-ista-iq3xxs")
            self.assertEqual(q4_profs["qwen4_precision"]["plan"]["spec_type"], "ngram-mod")
            self.assertEqual(q4_profs["qwen4_deep"]["model_id"], "qwen4-strata-compact")
            self.assertEqual(q4_profs["qwen4_deep"]["patch"]["strata_loop"], "t2")

            ink_profs = {p["id"]: p for p in autotune.build_inkling_profiles(Config(), card, host=host_32, plat="windows")}
            self.assertEqual(tuple(ink_profs.keys()), autotune.INKLING_DEFAULT_PROFILE_IDS)
            for pid, p in ink_profs.items():
                self.assertTrue(p["ok"], f"{pid} failed at {free_mib} MiB free: {p['summary']}")
                offloaded = set(p["plan"].get("cpu_moe_blocks") or ())
                self.assertTrue(offloaded.isdisjoint(loop_core), f"{pid} offloaded Loop Core blocks: {offloaded}")
            self.assertEqual(ink_profs["inkling_fast"]["model_id"], "iq2-128k-dflash2")
            self.assertEqual(ink_profs["inkling_balanced"]["model_id"], "q2xl-dflash2-12g")
            self.assertTrue(ink_profs["inkling_balanced"]["recommended"])
            self.assertEqual(ink_profs["inkling_precision"]["model_id"], "iq3-dflash2")
            self.assertEqual(ink_profs["inkling_precision"]["plan"]["context"], 65_536)
            self.assertEqual(ink_profs["inkling_long"]["model_id"], "iq2-128k-dflash2")
            self.assertEqual(ink_profs["inkling_long"]["plan"]["context"], 262_144)

        # At 11.2 GiB free, Inkling Speed (UD-IQ2_XXS) fits 100% in VRAM with 0 CPU blocks; giant 32 GB Inkling still fails
        card_112 = {
            "index": 0, "name": "NVIDIA GeForce RTX 4070 Ti", "vendor": "nvidia",
            "mem_total": 12_288.0, "mem_free": 11_469.0, "mem_used": 819.0, "mem_budget": 11_520.0,
        }
        ink_112 = {p["id"]: p for p in autotune.build_inkling_profiles(Config(), card_112, host=host_32, plat="windows")}
        self.assertEqual(ink_112["inkling_fast"]["plan"]["cpu_layers"], 0)
        self.assertIn("100% VRAM", ink_112["inkling_fast"]["summary"])
        for giant_mid in ("q8xl-dflash2-32g", "unbound-q6k-32g", "nvfp4-dflash2-32g"):
            self.assertFalse(vram.plan_fit(Config(model=giant_mid), giant_mid, card_112, host_ram_gib=32.0)["ok"], giant_mid)

        # Live HTTP API & UI verification on an RTX 4070 Ti (12 GB) mock Station
        with isolated_env() as tmp, mock.patch("ai_station.mock.MOCK_GPUS", [dict(card_112)]):
            cfg = Config(mock=True, station_port=0, storage_dir=str(tmp / "s"), models_dir=str(tmp / "m"), scan_dirs=[])
            station = app.Station(cfg)
            station.gpu_monitor.host = dict(host_32)
            self.assertEqual(station.active_model_id, "qwen4-ista-iq2s")

            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, html = _http_req(f"{base}/")
                self.assertEqual(code, 200)
                self.assertIn("profileTabQwen4", html)
                self.assertIn("profileTabInkling", html)

                code, pres_raw = _http_req(f"{base}/api/presets")
                self.assertEqual(code, 200)
                pres = json.loads(pres_raw)
                self.assertEqual(len(pres["qwen4_profiles"]), 4)
                self.assertEqual(len(pres["inkling_profiles"]), 4)

                code, st_raw = _http_req(f"{base}/api/state")
                self.assertEqual(code, 200)
                st = json.loads(st_raw)
                self.assertEqual(len(st["inkling_profiles"]), 4)

                for pid, expected_mid in (
                    ("inkling_balanced", "q2xl-dflash2-12g"),
                    ("inkling_precision", "iq3-dflash2"),
                    ("inkling_long", "iq2-128k-dflash2"),
                    ("qwen4_balanced", "qwen4-ista-iq2s"),
                ):
                    code, ap_raw = _http_req(f"{base}/api/preset", {"preset": pid, "load": False})
                    self.assertEqual(code, 200, f"{pid}: {ap_raw}")
                    ap = json.loads(ap_raw)
                    self.assertTrue(ap["ok"], pid)
                    self.assertEqual(ap["model_id"], expected_mid, pid)
                    self.assertEqual(station.active_model_id, expected_mid, pid)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_rx9070xt_presets_strata_wmma_and_http_api(self) -> None:
        """RX 9070 XT (16 GB RDNA 4) gets calibrated Strata reserves, WMMA env flags, and tuned Qwen4/Inkling/Overview presets."""
        # 1. GPU detection: RX 9070 / RX 9070 XT (with or without space) only; excludes 12 GB GRE, R9700, 9060 XT, 6800 XT
        for name, total in (
            ("AMD Radeon RX 9070 XT", 16304.0),
            ("AMD Radeon RX 9070XT", 16384.0),
            ("AMD Radeon RX 9070", 16304.0),
            ("RX 9070 XT", 0.0),
        ):
            self.assertTrue(is_rx9070_16gb({"name": name, "mem_total": total}), (name, total))
        for name, total in (
            ("AMD Radeon RX 9070 GRE", 0.0),
            ("AMD Radeon RX 9070 GRE", 12288.0),
            ("AMD Radeon RX 9070 XT", 12288.0),
            ("AMD Radeon RX 9070 XT", 32768.0),
            ("AMD Radeon AI PRO R9700", 32768.0),
            ("AMD Radeon RX 9060 XT", 16384.0),
            ("AMD Radeon RX 6800 XT", 16368.0),
        ):
            self.assertFalse(is_rx9070_16gb({"name": name, "mem_total": total}), (name, total))

        def _card(free_mib: float) -> dict:
            return {
                "index": 0,
                "name": "AMD Radeon RX 9070 XT",
                "vendor": "amd",
                "mem_total": 16304.0,
                "mem_free": free_mib,
                "mem_used": 16304.0 - free_mib,
                "mem_budget": 15536.0,
            }

        card_idle = _card(15564.0)  # ~15.2 GiB free
        host_32 = {"ram_total_gib": 32.0, "ram_avail_gib": 22.0, "cpu_cores": 16}

        # 2. Strata reserve floors, and multi-slot auto context cap
        for plat, loop, exp_res in (
            ("windows", "off", 1280),
            ("windows", "t2", 1280),
            ("linux", "off", 1024),
            ("linux", "t2", 512),
        ):
            plan = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact", strata_loop=loop),
                "qwen4-strata-compact", card_idle, host_ram_gib=32.0, plat=plat,
            )
            self.assertTrue(plan["ok"], (plat, loop))
            self.assertEqual(plan["strata_variant"], "rx9070")
            self.assertEqual(plan["strata_vram_reserve_mib"], exp_res, (plat, loop))
            self.assertEqual(plan["strata_route"], "main", (plat, loop))

        # Explicit user reserve overrides the RX 9070 auto floor; multi-slot auto context caps to 128K (2) / 64K (4)
        p_explicit = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", strata_vram_reserve_mib=2048),
            "qwen4-strata-compact", card_idle, host_ram_gib=32.0, plat="windows",
        )
        self.assertEqual(p_explicit["strata_vram_reserve_mib"], 2048)
        for slots, exp_ctx in ((2, 131_072), (3, 65_536), (4, 65_536)):
            p_multi = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact", slots=slots, strata_kv="q4_0"),
                "qwen4-strata-compact", card_idle, host_ram_gib=32.0, plat="windows",
            )
            self.assertTrue(p_multi["ok"], slots)
            self.assertEqual(p_multi["context"], exp_ctx, slots)

        with isolated_env() as root, _FakeExactFiles() as ff:
            work, models = root / "work", root / "models"
            plat = strata_engine.current_platform()
            pkg = strata_engine.select_engine_package(card_idle, plat)
            assert pkg is not None
            _create_fake_strata_install(work, models, pkg, fake_files=ff, include_mtp=True, include_loop=True)
            cfg = Config(
                model="qwen4-strata-compact", storage_dir=str(work), models_dir=str(models),
                extra_env="STRATA_PREFILL_CPU_SHARE=0",
            )
            launch = sup_mod.build_launch_spec(cfg, "qwen4-strata-compact", "vulkan", card_idle, host_ram_gib=32.0)
            self.assertTrue(launch["ok"], launch.get("error"))
            # A value from extra_env must not be clobbered by run_config["env"]
            self.assertEqual(launch["env"].get("STRATA_PREFILL_CPU_SHARE"), "0")
            self.assertNotIn("STRATA_PREFILL_CPU_SHARE", launch["run_config"]["env"])
            # Settings of the removed strata-q4-lite engine are gone
            self.assertFalse([k for k in launch["run_config"]["env"] if k.startswith(("STRATA_Q4_PF", "STRATA_HIP_"))])

        # 3. Qwen4 & Inkling 2 default profiles across Windows desktop VRAM levels and Linux
        for plat, free_mib, exp_fast_res, exp_deep_res, exp_fast_ctx in (
            ("windows", 15564.0, 1280, 1280, 131_072),
            ("windows", 14848.0, 1280, 1280, 131_072),
            ("windows", 13824.0, 1280, 1280, 65_536),
            ("linux", 15770.0, 1024, 512, 131_072),
        ):
            card = _card(free_mib)
            q4 = {p["id"]: p for p in autotune.build_qwen4_profiles(Config(), card, host=host_32, plat=plat)}
            self.assertEqual(tuple(q4.keys()), autotune.QWEN4_DEFAULT_PROFILE_IDS)
            self.assertTrue(all(p["ok"] for p in q4.values()))
            self.assertTrue(q4["qwen4_fast"]["recommended"])
            self.assertEqual(q4["qwen4_fast"]["model_id"], "qwen4-strata-compact")
            self.assertEqual(q4["qwen4_fast"]["engine_short"], "Strata HIP RDNA4")
            self.assertEqual(q4["qwen4_fast"]["patch"]["strata_vram_reserve_mib"], exp_fast_res)
            self.assertEqual(q4["qwen4_fast"]["plan"]["context"], exp_fast_ctx)
            at_fast = autotune.compute_autotune(Config(), "qwen4-strata-compact", card, host=host_32, mode="max_speed", plat=plat)
            self.assertEqual(q4["qwen4_fast"]["patch"], at_fast["patch"])
            if free_mib >= 14848.0:
                self.assertEqual(q4["qwen4_fast"]["plan"]["strata_expert_gpu_pct"], 100)
                self.assertEqual(q4["qwen4_deep"]["plan"]["strata_expert_gpu_pct"], 100)
            self.assertEqual(q4["qwen4_balanced"]["model_id"], "qwen4-strata-iq2s")
            self.assertEqual(q4["qwen4_balanced"]["plan"]["engine"], "strata")
            self.assertEqual(q4["qwen4_balanced"]["plan"]["strata_route"], "main")
            self.assertEqual(q4["qwen4_precision"]["model_id"], "qwen4-strata-iq3xxs")
            self.assertEqual(q4["qwen4_precision"]["plan"]["engine"], "strata")
            self.assertEqual(q4["qwen4_deep"]["model_id"], "qwen4-strata-compact")
            self.assertEqual(q4["qwen4_deep"]["patch"]["strata_loop"], "t2")
            self.assertFalse(q4["qwen4_deep"]["patch"]["spec_enabled"])
            self.assertEqual(q4["qwen4_deep"]["patch"]["strata_vram_reserve_mib"], exp_deep_res)

        loop_core = set(range(6, 18))
        for free_mib in (15564.0, 14848.0, 13824.0):
            ink = {p["id"]: p for p in autotune.build_inkling_profiles(Config(), _card(free_mib), host=host_32)}
            self.assertEqual(tuple(ink.keys()), autotune.INKLING_DEFAULT_PROFILE_IDS)
            for pid, p in ink.items():
                self.assertTrue(p["ok"], f"{pid} failed at {free_mib}: {p['summary']}")
                self.assertTrue(set(p["plan"].get("cpu_moe_blocks") or ()).isdisjoint(loop_core), pid)
            self.assertEqual(ink["inkling_fast"]["model_id"], "q2xl-dflash2-12g")
            self.assertEqual(ink["inkling_fast"]["plan"]["context"], 131_072)
            self.assertEqual(ink["inkling_fast"]["plan"]["cpu_layers"], 0)
            self.assertTrue(ink["inkling_balanced"]["recommended"])
            self.assertEqual(ink["inkling_balanced"]["model_id"], "iq3-dflash2")
            self.assertEqual(ink["inkling_precision"]["model_id"], "q3xl-ngram")
            self.assertEqual(ink["inkling_long"]["model_id"], "q2xl-dflash2-12g")
            self.assertEqual(ink["inkling_long"]["plan"]["context"], 262_144)
        ink_idle = {p["id"]: p for p in autotune.build_inkling_profiles(Config(), card_idle, host=host_32)}
        self.assertEqual(ink_idle["inkling_long"]["plan"]["cpu_layers"], 0)
        self.assertEqual(ink_idle["inkling_long"]["badge"], "256K VRAM")
        ink_tight = {p["id"]: p for p in autotune.build_inkling_profiles(Config(), _card(13312.0), host=host_32)}
        self.assertGreater(ink_tight["inkling_balanced"]["plan"]["cpu_layers"], 0)
        self.assertIn("% GPU", ink_tight["inkling_balanced"]["badge"])

        # 4. Live mock Station + HTTP Overview & profile preset API on RX 9070 XT
        with isolated_env() as tmp, mock.patch("ai_station.mock.MOCK_GPUS", [dict(card_idle)]):
            cfg = Config(mock=True, station_port=0, open_window=False, storage_dir=str(tmp / "s"), models_dir=str(tmp / "m"), scan_dirs=[])
            station = app.Station(cfg)
            station.gpu_monitor.host = dict(host_32)
            expected_res = strata_engine.rx9070_vram_reserve_mib(is_windows=(os.name == "nt"), mtp_on=True)
            self.assertEqual(station.active_model_id, "qwen4-strata-compact")
            self.assertEqual(station.config.strata_vram_reserve_mib, expected_res)

            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                for pid, exp_mid, exp_slots in (
                    ("gpu_auto", "qwen4-strata-compact", 1),
                    ("gpu_fast", "qwen4-strata-compact", 1),
                    ("gpu_multi", "qwen4-strata-compact", 2),
                    ("gpu_cyber", "cyber-iq3-16g", 1),
                    ("gpu_writing", "gemma4-12b-q8-16g", 1),
                ):
                    code, raw = _http_req(f"{base}/api/presets?preset={pid}")
                    self.assertEqual(code, 200, (pid, raw))
                    gp = json.loads(raw)["gpu_preset"]
                    self.assertTrue(gp["ok"], (pid, gp))
                    self.assertFalse(gp["fallback"], (pid, gp))
                    self.assertEqual(gp["model_id"], exp_mid, pid)
                    self.assertEqual(gp["plan"]["slots"], exp_slots, pid)

                multi = station.gpu_preset("gpu_multi")
                self.assertEqual(multi["plan"]["context"], 131_072)
                self.assertEqual(multi["plan"]["kv_k"], "q4_0")
                self.assertTrue(multi["patch"]["main_first"])
                self.assertEqual(multi["reason"], "")
                applied = station.apply_preset("gpu_multi", expected=multi, persist=False, load=True)
                self.assertTrue(applied["loaded"], applied)
                self.assertTrue(station.gpu_preset("gpu_multi")["configured"])

                saved_4 = station.save_preset_tuning("gpu_multi", multi["gpu"], {"slots": 4})
                self.assertEqual(saved_4["plan"]["slots"], 4)
                self.assertEqual(saved_4["plan"]["context"], 65_536)

                code, raw_deep = _http_req(f"{base}/api/preset", {"preset": "qwen4_deep", "load": False})
                self.assertEqual(code, 200, raw_deep)
                self.assertEqual(station.config.strata_loop, "t2")
                code, raw_long = _http_req(f"{base}/api/preset", {"preset": "inkling_long", "load": False})
                self.assertEqual(code, 200, raw_long)
                self.assertEqual(station.active_model_id, "q2xl-dflash2-12g")
                self.assertEqual(station.config.context_size, 262_144)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_rx9070_main_route_gguf_ple_io_dflash2_and_rocm(self) -> None:
        import types

        card_9070 = {
            "index": 0,
            "name": "AMD Radeon RX 9070 XT",
            "vendor": "amd",
            "mem_total": 16304.0,
            "mem_free": 15564.0,
            "mem_used": 740.0,
            "mem_budget": 15536.0,
        }
        card_4090 = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4090",
            "vendor": "nvidia",
            "mem_total": 24564.0,
            "mem_free": 23500.0,
            "mem_used": 1064.0,
        }

        # 1. Config / settings / CLI validation for strata_ple_io & strata_drafting
        self.assertEqual(Config().strata_ple_io, "auto")
        self.assertEqual(Config().strata_drafting, "auto")
        with self.assertRaises(ValueError):
            Config(strata_ple_io="bogus").validate()
        with self.assertRaises(ValueError):
            Config(strata_drafting="bogus").validate()
        exported = settings_mod.export_settings(Config())
        self.assertEqual(exported["choices"]["strata_ple_io"], ["auto", "mmap", "ram", "direct"])
        self.assertEqual(exported["choices"]["strata_drafting"], ["auto", "mtp", "dflash2", "off"])
        parsed = app.build_parser().parse_args(["--strata-ple-io", "mmap", "--strata-drafting", "dflash2"])
        self.assertEqual(parsed.strata_ple_io, "mmap")
        self.assertEqual(parsed.strata_drafting, "dflash2")

        # 2. select_route across HIP/CUDA/.strata/GGUF and fallback gates
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng_q4_only = td_p / "q4_only"
            eng_q4_only.mkdir()
            (eng_q4_only / strata_engine.engine_exe_name()).write_bytes(b"q4")
            eng_main_only = td_p / "main_only"
            eng_main_only.mkdir()
            (eng_main_only / strata_engine.main_engine_exe_name()).write_bytes(b"main")

            for engine in (None, eng_main_only, eng_q4_only):
                self.assertEqual(strata_engine.select_route("qwen4-strata-compact", "hip", engine)[0], "main")
            self.assertEqual(strata_engine.select_route("qwen4-strata-compact", "cuda", eng_main_only)[0], "main")
            self.assertEqual(strata_engine.select_route("qwen4-strata-compact", "cuda", eng_q4_only)[0], "q4_lite")
            self.assertEqual(strata_engine.select_route("qwen4-strata-iq2s", "hip"), ("main", None))
            self.assertIn("require the main", strata_engine.select_route("qwen4-strata-iq2s", "hip", eng_q4_only)[1])

        # 3. GGUF builds on HIP cap slots=1 and disable Loop T=2; CUDA allows 2 slots; DFlash-2 only on 1-slot main
        p_gg_hip = strata_engine.plan_strata(
            Config(model="qwen4-strata-iq2s", slots=2, strata_loop="t2"),
            "qwen4-strata-iq2s", card_9070, host_ram_gib=64.0, avail_ram_gib=52.0, plat="linux",
        )
        self.assertTrue(p_gg_hip["ok"])
        self.assertEqual(p_gg_hip["strata_route"], "main")
        self.assertEqual(p_gg_hip["slots"], 1)
        self.assertEqual(p_gg_hip["strata_loop"], "off")
        p_df2_multi = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", slots=2, strata_drafting="dflash2"),
            "qwen4-strata-compact", card_4090, host_ram_gib=64.0, plat="linux",
        )
        self.assertEqual(p_df2_multi["spec_type"], "mtp")
        self.assertEqual(p_df2_multi["slots"], 2)
        p_df2_hip = strata_engine.plan_strata(
            Config(model="qwen4-strata-compact", strata_drafting="dflash2"),
            "qwen4-strata-compact", card_9070, host_ram_gib=64.0, avail_ram_gib=52.0, plat="windows",
        )
        self.assertEqual(p_df2_hip["spec_type"], "dflash2")
        self.assertEqual(p_df2_hip["strata_ple_io"], "mmap")

        # 4. effective_ple_io (RDNA 4 64 GB -> mmap; tight RAM -> direct/auto; explicit override)
        self.assertEqual(
            strata_engine.effective_ple_io(
                Config(), backend="hip", variant="rx9070", route="q4_lite",
                host_ram_gib=64.0, avail_ram_gib=50.0, ple_gib=20.3, spill_gib=0.0,
            )[0],
            "mmap",
        )
        self.assertEqual(
            strata_engine.effective_ple_io(
                Config(), backend="hip", variant="rx9070", route="main",
                host_ram_gib=32.0, avail_ram_gib=18.0, ple_gib=20.3, spill_gib=4.0,
            )[0],
            "direct",
        )
        self.assertEqual(
            strata_engine.effective_ple_io(
                Config(), backend="hip", variant="rx9070", route="q4_lite",
                host_ram_gib=32.0, avail_ram_gib=18.0, ple_gib=20.3, spill_gib=4.0,
            )[0],
            "auto",
        )
        self.assertEqual(
            strata_engine.effective_ple_io(
                Config(strata_ple_io="ram"), backend="hip", variant="rdna2", route="q4_lite",
                host_ram_gib=32.0, avail_ram_gib=10.0, ple_gib=20.3, spill_gib=0.0,
            )[0],
            "ram",
        )

        # 5. build_run_config / build_command + strata_runner hooks (DFlash-2 native path & q4_lite --ple-io)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = td_p / "ctrl"
            ctrl.mkdir()
            eng = td_p / "eng"
            eng.mkdir()
            (eng / strata_engine.main_engine_exe_name()).write_bytes(b"m")
            (eng / strata_engine.engine_exe_name()).write_bytes(b"q")
            mp = strata_engine.main_tier_paths(td_p / "models" / strata_engine.MODEL_DIR, "Compact")
            (mp["pack"] / "tokenizer").mkdir(parents=True)
            for fn in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
                (mp["pack"] / "tokenizer" / fn).write_text("{}")
            mp["gguf"].write_bytes(b"g")
            mp["profile"].write_bytes(b"p")
            ple = td_p / "ple.gguf"
            ple.write_bytes(b"p")
            raw = td_p / "raw.strata"
            raw.write_bytes(b"r")
            df2_root = td_p / "sibling_strata"
            df2_pack = df2_root / "dflash2" / "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
            df2_pack.parent.mkdir(parents=True)
            df2_pack.write_bytes(b"DF2P")

            cfg_df2 = Config(model="qwen4-strata-compact", strata_drafting="dflash2")
            cmd, env, rc = strata_engine.build_command(
                cfg_df2,
                model_id="qwen4-strata-compact",
                api_model_id="qwen4-35b-a3b-compact",
                subagent_model_id="qwen4-sub",
                control_root=ctrl,
                engine_dir=eng,
                comp_dir=td_p / "comps",
                bootstrap=td_p / "runner.py",
                model_path=raw,
                ple_path=ple,
                tokenizer_dir=None,
                plan=p_df2_hip,
                run_config_path=td_p / "run.json",
                prep_paths=mp,
                dflash2_path=df2_pack,
                strata_data_root=td_p / "own_data",
            )
            self.assertEqual(rc["drafting"], "dflash2")
            self.assertNotIn("draft_model", rc)
            self.assertEqual(env.get("AI_STATION_STRATA_DFLASH2_DATA_DIR"), str(df2_root.resolve()))
            self.assertIn("--ple-io", rc["args"])
            self.assertEqual(rc["args"][rc["args"].index("--ple-io") + 1], "mmap")

            # The main CUDA engine picks its GPU through CUDA_VISIBLE_DEVICES and rejects --device
            cfg_cuda = Config(model="qwen4-strata-compact")
            p_cuda = strata_engine.plan_strata(
                cfg_cuda, "qwen4-strata-compact", card_4090, host_ram_gib=64.0, avail_ram_gib=52.0, plat="windows",
            )
            for route, device in (("main", False), ("q4_lite", True)):
                rc_cuda = strata_engine.build_run_config(
                    cfg_cuda,
                    model_id="qwen4-strata-compact",
                    api_model_id="qwen4-35b-a3b-compact",
                    subagent_model_id="qwen4-sub",
                    control_root=ctrl,
                    engine_dir=eng,
                    model_path=raw,
                    ple_path=ple,
                    tokenizer_dir=mp["pack"] / "tokenizer",
                    plan={**p_cuda, "strata_route": route},
                    prep_paths=mp,
                )
                self.assertEqual("--device" in rc_cuda["args"], device, route)
                self.assertEqual("--kv-grow" in rc_cuda["args"], not device, route)

            # Fallback from main (ple_io="direct") to q4_lite with auto config omits --ple-io
            p_rdna2 = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact"), "qwen4-strata-compact", RX_6800_XT_DESKTOP_3GB,
                host_ram_gib=32.0, avail_ram_gib=20.0, plat="windows",
            )
            self.assertEqual(p_rdna2["strata_ple_io"], "direct")
            p_rdna2["strata_route"] = "q4_lite"
            rc_fb = strata_engine.build_run_config(
                Config(model="qwen4-strata-compact"),
                model_id="qwen4-strata-compact",
                api_model_id="qwen4-35b-a3b-compact",
                subagent_model_id="qwen4-sub",
                control_root=ctrl,
                engine_dir=eng,
                model_path=raw,
                ple_path=ple,
                tokenizer_dir=mp["pack"] / "tokenizer",
                plan=p_rdna2,
            )
            self.assertNotIn("--ple-io", rc_fb["args"])

            # Verify strata_runner hooks with stubbed strata_control package
            class _FakeHaloDict(dict):
                def __setitem__(self, k, v):
                    raise AssertionError("must bypass overridden __setitem__")

            fake_pkg = types.ModuleType("strata_control")
            fake_qf = types.ModuleType("strata_control.qwen4_family")
            fake_qf.STRATA_SERVE_FLAGS = _FakeHaloDict({"--model": 1})
            fake_qf.STRATA_SERVE_IGNORED = frozenset({"--ple-io"})
            fake_df = types.ModuleType("strata_control.drafting")
            fake_df.QWEN4_CONVERTED_NAME = "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
            fake_df.QWEN4_PACK_NAME = "qwen4-35b-a3b-dflash2.q4_0.pack"
            fake_df.data_dir_of = lambda _args: td_p / "models"
            fake_pkg.qwen4_family = fake_qf
            fake_pkg.drafting = fake_df
            q4_cfg_file = td_p / "q4.json"
            q4_cfg_file.write_text(json.dumps({"exe": str(eng / "strata-q4-lite.exe"), "args": ["--ple-io", "mmap"]}))
            with mock.patch.dict(sys.modules, {
                "strata_control": fake_pkg,
                "strata_control.qwen4_family": fake_qf,
                "strata_control.drafting": fake_df,
            }):
                strata_runner._allow_strata_q4lite_ple_io(q4_cfg_file)
                self.assertEqual(fake_qf.STRATA_SERVE_FLAGS.get("--ple-io"), 1)
                self.assertNotIn("--ple-io", fake_qf.STRATA_SERVE_IGNORED)
                strata_runner._route_strata_dflash2_data_dir(td_p / "run.json", str(df2_root))
                self.assertEqual(fake_df.data_dir_of([]), df2_root)

            # GGUF run_env (STRATA_SPEC_COST=1 on IQ2_S)
            rc_iq2 = strata_engine.build_run_config(
                Config(model="qwen4-strata-iq2s"),
                model_id="qwen4-strata-iq2s",
                api_model_id="qwen4-35b-a3b-gsq-rco-iq2_s",
                subagent_model_id="qwen4-sub",
                control_root=ctrl,
                engine_dir=eng,
                model_path=raw,
                ple_path=ple,
                tokenizer_dir=None,
                plan=p_gg_hip,
                prep_paths=mp,
            )
            self.assertEqual(rc_iq2["env"].get("STRATA_SPEC_COST"), "1")

        # 6. CUDA ENGINE_PACKAGES follow Control, GGUF_FILES pinned SHA-256s & aliases, provision asset keys
        for plat in ("windows", "linux"):
            for var in ("cuda12", "cuda13"):
                pkg = strata_engine.ENGINE_PACKAGES[(plat, "cuda", var)]
                self.assertEqual(pkg["version"], strata_engine.CONTROL_VERSION, (plat, var))
                self.assertEqual(len(pkg["sha256"]), 64)
        for fname, (repo, rev, remote, size, sha) in strata_engine.GGUF_FILES.items():
            self.assertEqual(len(rev), 40, fname)
            self.assertGreater(size, 100_000_000, fname)
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), fname)
            self.assertIn(f"/{repo}/resolve/{rev}/{remote}", strata_engine.gguf_hf_url(fname))
        for alias, target in (
            ("strata-iq2s", "qwen4-strata-iq2s"),
            ("strata-iq3xxs", "qwen4-strata-iq3xxs"),
            ("strata-q3kxxs", "qwen4-strata-q3kxxs"),
            ("strata-q3k", "qwen4-strata-q3k"),
        ):
            self.assertEqual(catalog.resolve_model_id(alias), target)

        with isolated_env() as root, _FakeExactFiles() as ff:
            work, models = root / "work", root / "models"
            ista_dir = models / strata_engine.ISTA_DIR
            ista_dir.mkdir(parents=True)
            s1_name = strata_engine.BUILDS["qwen4-strata-iq2s"]["file"]
            ff.touch(ista_dir / s1_name, strata_engine.GGUF_FILES[s1_name][3])
            ff.touch(ista_dir / strata_engine.ISTA_PLE_Q8_FILE, strata_engine.GGUF_FILES[strata_engine.ISTA_PLE_Q8_FILE][3])
            cfg_p = Config(model="qwen4-strata-iq2s", storage_dir=str(work), models_dir=str(models), vision=False, scan_dirs=[])
            assets_gg = provision.resolve_model_assets(cfg_p, "qwen4-strata-iq2s", {}, card=card_9070, host_ram_gib=64.0)
            miss_keys = {f["key"] for f in assets_gg["missing"]}
            self.assertEqual(miss_keys, {"strata_gguf_prep"})
            self.assertEqual(assets_gg["strata_route"], "main")
            cfg_df = Config(
                model="qwen4-strata-compact", strata_drafting="dflash2",
                storage_dir=str(work), models_dir=str(models), vision=False, scan_dirs=[],
            )
            assets_df = provision.resolve_model_assets(cfg_df, "qwen4-strata-compact", {}, card=card_9070, host_ram_gib=64.0)
            self.assertIn("strata_main_prep", {f["key"] for f in assets_df["missing"]})
            self.assertIn("strata_dflash2", {f["key"] for f in assets_df["missing"]})

        # 7. qwen4.plan_ista keeps PLE Q8_0 in RAM when cpu_layers > 0 and 64 GB RAM fits
        card_tight = dict(card_9070, mem_free=10240.0, mem_used=6064.0)
        p_ista_64 = qwen4_engine.plan_ista(
            Config(model="qwen4-ista-iq3xxs", backend="vulkan"),
            "qwen4-ista-iq3xxs", card_tight, host_ram_gib=64.0, avail_ram_gib=52.0,
        )
        self.assertGreater(p_ista_64["cpu_layers"], 0)
        self.assertTrue(p_ista_64["ple_in_ram"])
        p_ista_low = qwen4_engine.plan_ista(
            Config(model="qwen4-ista-iq3xxs", backend="vulkan"),
            "qwen4-ista-iq3xxs", card_tight, host_ram_gib=64.0, avail_ram_gib=18.0,
        )
        self.assertFalse(p_ista_low["ple_in_ram"])

        # 8. llama.cpp ROCm 10.0 assets, HSA_OVERRIDE_GFX_VERSION scoping, BLAS check, backend routing
        rocm_assets = llamacpp_engine.release_assets("rocm")
        self.assertEqual(len(rocm_assets), 1)
        rocm_url, rocm_name = rocm_assets[0]
        self.assertIn("rocm-10.0", rocm_url)
        self.assertIn("rocm-10.0", rocm_name)
        self.assertIn(rocm_name, llamacpp_engine.ENGINE_SHA256)
        self.assertTrue(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 6700 XT"}, plat="linux"))
        self.assertTrue(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 6600"}, plat="linux"))
        self.assertFalse(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 9070 XT"}, plat="linux"))
        self.assertFalse(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 9070"}, plat="linux"))
        self.assertFalse(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 7900 XTX"}, plat="linux"))
        self.assertFalse(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 6800 XT"}, plat="linux"))
        self.assertFalse(llamacpp_engine.needs_hsa_gfx1030_override({"name": "AMD Radeon RX 6700 XT"}, plat="windows"))
        self.assertEqual(qwen4_engine.effective_runtime_backend("qwen4-ista-iq2s", "rocm", card_9070), "rocm")
        self.assertEqual(qwen4_engine.effective_runtime_backend("qwen4-ista-iq2s", "auto", card_9070), "vulkan")
        with isolated_env() as root:
            cfg_r = Config(storage_dir=str(root / "w"), models_dir=str(root / "m"), scan_dirs=[])
            self.assertEqual(llamacpp_engine.backend_bin_dir(cfg_r, "rocm").name, llamacpp_engine.pinned_tag("rocm") + "-rocm")
            legacy = cfg_r.resolved_bin_dir() / "rocm-gfx1030"
            legacy.mkdir(parents=True)
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (legacy / exe_name).write_bytes(b"bin")
            self.assertEqual(llamacpp_engine.find_llama_server(cfg_r, "rocm"), legacy / exe_name)
        if os.name == "nt":
            self.assertEqual(llamacpp_engine.rocm_windows_blas_missing(env={"PATH": ""}), ["rocblas.dll", "hipblaslt.dll"])
            with tempfile.TemporaryDirectory() as td:
                bdir = Path(td) / "bin"
                bdir.mkdir()
                (bdir / "rocblas.dll").write_bytes(b"x")
                (bdir / "hipblaslt.dll").write_bytes(b"x")
                self.assertEqual(llamacpp_engine.rocm_windows_blas_missing(env={"HIP_PATH": td, "PATH": ""}), [])

    def test_qwen4_loop_wrap_recovery_config_detector_and_runner_patch(self) -> None:
        # 1. Default Qwen4 Strata run config enables wrap loop recovery + reasoning_close_retry,
        #    and honors AI_STATION_STRATA_LOOP_RECOVERY overrides.
        self.assertEqual(strata_engine.effective_loop_recovery(""), "wrap")
        self.assertEqual(strata_engine.effective_loop_recovery("AI_STATION_STRATA_LOOP_RECOVERY=off"), False)
        self.assertEqual(strata_engine.effective_loop_recovery("AI_STATION_STRATA_LOOP_RECOVERY=stop"), "stop")
        self.assertEqual(strata_engine.effective_loop_recovery("AI_STATION_STRATA_LOOP_RECOVERY=recover"), "recover")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl, eng = td_p / "ctrl", td_p / "eng"
            eng.mkdir()
            (eng / strata_engine.engine_exe_name()).write_bytes(b"exe")
            raw, ple, tok = td_p / "Compact.strata", td_p / "PLE-Q8.gguf", td_p / "tokenizer"
            tok.mkdir()
            plan = strata_engine.plan_strata(
                Config(model="qwen4-strata-compact"),
                "qwen4-strata-compact",
                RX_6800_XT_DESKTOP_2GB,
                host_ram_gib=32.0,
                plat="windows",
            )
            rc = strata_engine.build_run_config(
                Config(model="qwen4-strata-compact"),
                model_id="qwen4-strata-compact",
                api_model_id="qwen4-35b-a3b-compact",
                subagent_model_id="qwen4-sub",
                control_root=ctrl,
                engine_dir=eng,
                model_path=raw,
                ple_path=ple,
                tokenizer_dir=tok,
                plan=plan,
            )
            self.assertEqual(rc["reasoning_loop_recovery"], "wrap")
            self.assertTrue(rc["reasoning_close_retry"])

            rc_off = strata_engine.build_run_config(
                Config(model="qwen4-strata-compact", extra_env="AI_STATION_STRATA_LOOP_RECOVERY=off"),
                model_id="qwen4-strata-compact",
                api_model_id="qwen4-35b-a3b-compact",
                subagent_model_id="qwen4-sub",
                control_root=ctrl,
                engine_dir=eng,
                model_path=raw,
                ple_path=ple,
                tokenizer_dir=tok,
                plan=plan,
            )
            self.assertFalse(rc_off["reasoning_loop_recovery"])

        # 2. Tight-tail detector catches Qwen4 rumination loops early without false positives on normal coding thoughts.
        loop_text = (
            "Hmm, OK. Let me just do it. Let me read the output file. Let me do it.\n"
            "OK, enough. Let me just do it. Let me read the output file. Let me do it.\n"
            "Hmm, let me think. OK, enough. Let me just do it. Let me read the output file. Let me do it.\n"
            "OK, let me just do it. Let me read the output file. Let me do it.\n"
            "Hmm, OK. Let me just do it. Let me read the output file. Let me do it.\n"
            "OK, let me stop. Let me just read the output file. Let me do it. Let me read the file. Let me do it.\n"
        ) * 3
        wrapped_cov = strata_runner.enhanced_reasoning_repeat_coverage(lambda _text: 0.0)
        self.assertGreaterEqual(wrapped_cov(loop_text), 0.55)

        normal_coding = (
            "Let me inspect ai_station/wddm.py and hardware.py for the AMD power limit query.\n"
            "First, check PMLOG_BOARD_POWER (73) and PMLOG_ASIC_POWER (23) priority order.\n"
            "Second, bind ADL2_Adapter_PMLog_SensorLimits_Get using _AdlPmLogSensorLimits.\n"
            "Third, update dashboard.html renderCharts to auto-scale Watt power when power_limit is absent.\n"
            "Fourth, verify each unit test assertion:\n"
            "  assert row['power'] == 257.0\n"
            "  assert row['temp'] == 78.0\n"
            "  assert row['fan'] == 49.0\n"
            "  assert row['sm_clock'] == 2237\n"
            "  assert row['mem_clock'] == 1982\n"
            "Now check the Strata control server loop recovery path across v0.2.33 and v0.2.35.\n"
            "When reasoning_repeat_coverage exceeds LOOP_COVERAGE, wrap closes </think> without breaking KV prefix.\n"
        ) * 4
        self.assertEqual(wrapped_cov(normal_coding), 0.0)

        # 3. In-memory server.py patcher activates "wrap" on Strata 0.1.83-0.1.85 shapes, preserves native "wrap",
        #    and safely degrades on unrecognized server code.
        sample_server = (
            "class Svc:\n"
            "    def run(self, trace=None):\n"
            "        recovery_count = 0\n"
            "        n = 512\n"
            "        thought = 512\n"
            "        st = {}\n"
            "        repeat_coverage = 0.8\n"
            "        LOOP_COVERAGE = 0.25\n"
            "        emb = None\n"
            "        for _ in range(1):\n"
            "            seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed\n"
            "            for _tok in (1,):\n"
            "                if repeat_coverage >= LOOP_COVERAGE:\n"
            '                    if self.reasoning_loop_recovery == "stop":\n'
            "                        looped = True        # #728\n"
            "                        break\n"
            "                    if not emb:\n"
            "                        recover_prompt = None\n"
            "            reached, opener = thought, ''\n"
            "            if wrap:\n"
            "                print(f\"[strata] thinking budget reached ({reached} tokens): wrapping up the thinking\", flush=True)\n"
            "            return wrap, loop_wrap, recovery_count, st, trace\n"
            "def validate(cfg):\n"
            '    recovery = cfg.get("reasoning_loop_recovery", False)\n'
            '    if recovery is not False and recovery not in ("stop", "recover"):\n'
            '        raise SystemExit("bad")\n'
            "    return recovery\n"
        )
        patched, ok = strata_runner.patch_server_source_for_loop_wrap(sample_server)
        self.assertTrue(ok)
        self.assertNotEqual(patched, sample_server)
        ns: dict = {}
        exec(compile(patched, "<test-server>", "exec"), ns)
        self.assertEqual(ns["validate"]({"reasoning_loop_recovery": "wrap"}), "wrap")
        svc = ns["Svc"]()
        svc.reasoning_loop_recovery = "wrap"
        svc.status_lock = threading.Lock()
        trace: dict = {}
        wrap_flag, loop_wrap_flag, rec_count, st_out, trace_out = svc.run(trace)
        self.assertTrue(wrap_flag)
        self.assertTrue(loop_wrap_flag)
        self.assertEqual(rec_count, 1)
        self.assertEqual(st_out["reasoning_recoveries"], 1)
        self.assertEqual(trace_out["reasoning_recoveries"], 1)
        self.assertEqual(trace_out["reasoning_repeat_coverage"], 0.8)

        # Already-native server is returned untouched with ok=True
        native_server = 'def parse_reasoning_loop_recovery(v): return v\n'
        same, native_ok = strata_runner.patch_server_source_for_loop_wrap(native_server)
        self.assertTrue(native_ok)
        self.assertEqual(same, native_server)

        # Unrecognized server degrades cleanly (ok=False) and runner strips "wrap" before running
        _, bad_ok = strata_runner.patch_server_source_for_loop_wrap("print('unrecognized')\n")
        self.assertFalse(bad_ok)

        runner_script = Path(__file__).resolve().parent.parent / "ai_station" / "engines" / "strata_runner.py"
        with isolated_env() as root:
            ctrl = root / "ctrl"
            (ctrl / "serve").mkdir(parents=True)
            (ctrl / "serve" / "__init__.py").write_text("", encoding="utf-8")
            seen_file = root / "seen.json"
            (ctrl / "serve" / "server.py").write_text(
                "import json, sys\nfrom pathlib import Path\n"
                "cfg = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text(encoding='utf-8'))\n"
                f"Path(r'{seen_file}').write_text(json.dumps(cfg), encoding='utf-8')\n",
                encoding="utf-8",
            )
            cfg_file = root / "run.json"
            cfg_file.write_text(json.dumps({"reasoning_loop_recovery": "wrap"}), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-B", "-u", str(runner_script), str(ctrl), str(cfg_file), "--port", "8003"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertFalse(json.loads(seen_file.read_text(encoding="utf-8"))["reasoning_loop_recovery"])

            # Control 0.1.89 closes a looping thought itself under the name "recover".
            server = ctrl / "serve" / "server.py"
            server.write_text(server.read_text(encoding="utf-8")
                              + "# wrapping up the thinking (reasoning_loop_recovery)\n", encoding="utf-8")
            cfg_file.write_text(json.dumps({"reasoning_loop_recovery": "wrap"}), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-B", "-u", str(runner_script), str(ctrl), str(cfg_file), "--port", "8003"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertEqual(json.loads(seen_file.read_text(encoding="utf-8"))["reasoning_loop_recovery"], "recover")

    def test_linux_amd_sysfs_fallback_names_match_llamacpp_and_strata(self) -> None:
        # 1. llamacpp.resolve_ggml_device handles parenthetical names, slash variants, PCI bus, and sysfs fallbacks
        with mock.patch.object(llamacpp_engine.subprocess, "run") as run:
            run.return_value = mock.Mock(
                stdout="Vulkan0: AMD Radeon 8060S (RADV GFX1151) (32768 MiB)\n", stderr="", returncode=0,
            )
            halo = {"name": "AMD Radeon 8060S (Strix Halo)", "vendor": "amd", "pool_device": True}
            self.assertEqual(llamacpp_engine.resolve_ggml_device(Path(__file__), halo, "vulkan"), "Vulkan0")

            run.return_value.stdout = "Vulkan0: AMD Radeon 8060S Graphics (RADV GFX1151) (32768 MiB)\n"
            self.assertEqual(llamacpp_engine.resolve_ggml_device(Path(__file__), halo, "vulkan"), "Vulkan0")

            slash = {"name": "AMD Radeon RX 7900 XT/XTX", "vendor": "amd", "pool_device": True}
            run.return_value.stdout = (
                "Vulkan0: NVIDIA GeForce RTX 5090 (32768 MiB)\n"
                "Vulkan1: AMD Radeon RX 7900 XTX (RADV NAVI31) (24576 MiB)\n"
            )
            self.assertEqual(llamacpp_engine.resolve_ggml_device(Path(__file__), slash, "vulkan"), "Vulkan1")

            # Both XT and XTX present -> ambiguous unless PCI bus disambiguates
            run.return_value.stdout = (
                "Vulkan0: AMD Radeon RX 7900 XT (0000:03:00.0) (20480 MiB)\n"
                "Vulkan1: AMD Radeon RX 7900 XTX (0000:04:00.0) (24576 MiB)\n"
            )
            self.assertIsNone(llamacpp_engine.resolve_ggml_device(Path(__file__), slash, "vulkan"))
            self.assertEqual(
                llamacpp_engine.resolve_ggml_device(Path(__file__), dict(slash, pci_bus="0000:04:00.0"), "vulkan"),
                "Vulkan1",
            )

            # Unlisted sysfs fallback matches unique vendor device, rejects ambiguous multi-AMD hosts
            unlisted = {"name": "AMD GPU (0x7590)", "vendor": "amd", "pool_device": True}
            run.return_value.stdout = (
                "Vulkan0: NVIDIA GeForce RTX 5090 (32768 MiB)\n"
                "Vulkan1: AMD Radeon RX 9060 XT (RADV GFX1200) (16384 MiB)\n"
            )
            self.assertEqual(llamacpp_engine.resolve_ggml_device(Path(__file__), unlisted, "vulkan"), "Vulkan1")
            self.assertIsNone(
                llamacpp_engine.resolve_ggml_device(Path(__file__), dict(unlisted, strata_hip_cards=2), "vulkan"),
            )
            run.return_value.stdout += "Vulkan2: AMD Radeon Graphics (RADV RAPHAEL) (512 MiB)\n"
            self.assertIsNone(llamacpp_engine.resolve_ggml_device(Path(__file__), unlisted, "vulkan"))

            # Unlisted generic GPU card fallback for Intel
            intel = {"name": "GPU card0 (0x8086:0x56a0)", "vendor": "intel", "pool_device": True}
            run.return_value.stdout = "Vulkan0: Intel(R) Arc(TM) A770 Graphics (16384 MiB)\n"
            self.assertEqual(llamacpp_engine.resolve_ggml_device(Path(__file__), intel, "vulkan"), "Vulkan0")

        # 2. strata.find_hip_device handles slash variants and parenthetical sysfs names
        listing = (
            "device 0: AMD Radeon RX 7900 XTX\n  arch gfx1100, 24.0 GiB, wave32\n"
            "device 1: AMD Radeon RX 7800 XT\n  arch gfx1101, 16.0 GiB, wave32\n"
            "device 2: AMD Radeon 8060S Graphics\n  arch gfx1151, 32.0 GiB, wave32\n"
        )
        with mock.patch.object(strata_engine.subprocess, "run", return_value=mock.Mock(stdout=listing)):
            self.assertEqual(
                strata_engine.find_hip_device(Path("."), "AMD Radeon RX 7900 XT/XTX", ("gfx1100", "gfx1101"), {}),
                0,
            )
            self.assertEqual(
                strata_engine.find_hip_device(Path("."), "AMD Radeon 8060S (Strix Halo)", ("gfx1100", "gfx1151"), {}),
                2,
            )

        # 3. strata.detect_engine_target handles unlisted AMD PCI device IDs and arch metadata
        for card, plat, expected in (
            ({"name": "AMD GPU (0x7590)", "vendor": "amd"}, "linux", ("hip", "rx9070")),
            ({"name": "AMD GPU (0x7590)", "vendor": "amd"}, "windows", ("hip", "rx9070")),
            ({"name": "AMD GPU (0x744c)", "vendor": "amd"}, "linux", ("hip", "rx7900")),
            ({"name": "AMD GPU (0x73bf)", "vendor": "amd"}, "linux", ("hip", "rx6000")),
            ({"name": "AMD GPU (0x1586)", "vendor": "amd"}, "linux", ("hip", "halo")),
            ({"name": "AMD GPU (0x9999)", "vendor": "amd", "pci_device_id": "0x7590"}, "linux", ("hip", "rx9070")),
            ({"name": "AMD GPU (0x9999)", "vendor": "amd", "arch": "gfx1200"}, "linux", ("hip", "rx9070")),
            ({"name": "AMD GPU (0xdead)", "vendor": "amd"}, "linux", None),
        ):
            self.assertEqual(strata_engine.detect_engine_target(card, plat), expected, (card, plat))

    def test_gguf_prepared_validation_and_mtp_failure_rejection(self) -> None:
        build = strata_engine.BUILDS["qwen4-strata-iq3xxs"]
        with isolated_env() as root:
            paths = strata_engine.gguf_prep_paths(root, build)
            # Empty touched files must NOT pass
            for p in (paths["gguf"], paths["profile"], paths["pack"] / "native_experts.txt",
                      paths["pack"] / "tokenizer" / "vocab.json", paths["mtp_rt"] / "dense.bin"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=False))
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=True))

            # Non-empty files with bad GGUF magic still fail
            paths["gguf"].write_bytes(b"NOPE\x00\x00")
            paths["profile"].write_bytes(b"prof")
            (paths["pack"] / "native_experts.txt").write_text("e\n", encoding="utf-8")
            for tname in strata_engine.COMPILED_TOKENIZER_FILES:
                (paths["pack"] / "tokenizer" / tname).write_text("x", encoding="utf-8")
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=False))

            # Valid GGUF magic + complete compiled tokenizer passes when need_mtp=False
            paths["gguf"].write_bytes(b"GGUF\x03\x00\x00\x00")
            self.assertTrue(strata_engine.is_gguf_prepared(paths, need_mtp=False))

            # Missing tokenizer file fails
            (paths["pack"] / "tokenizer" / "merges.txt").unlink()
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=False))
            (paths["pack"] / "tokenizer" / "merges.txt").write_text("a b\n", encoding="utf-8")

            # need_mtp=True requires non-empty dense.bin, dense.txt, and experts.txt
            (paths["mtp_rt"] / "dense.bin").write_bytes(b"bin")
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=True))
            (paths["mtp_rt"] / "dense.txt").write_text("d\n", encoding="utf-8")
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=True))
            (paths["mtp_rt"] / "experts.txt").write_text("", encoding="utf-8")
            self.assertFalse(strata_engine.is_gguf_prepared(paths, need_mtp=True))
            (paths["mtp_rt"] / "experts.txt").write_text("e\n", encoding="utf-8")
            self.assertTrue(strata_engine.is_gguf_prepared(paths, need_mtp=True))

            # ensure_gguf_prepared rejects mtp_ok=False when prepare_mtp=True
            (paths["mtp_rt"] / "experts.txt").unlink()
            with mock.patch.object(
                strata_engine, "_run_control_script",
                return_value={"ok": True, "trunk": str(paths["gguf"]), "mtp_ok": False},
            ):
                with self.assertRaisesRegex(RuntimeError, "Failed to prepare"):
                    strata_engine.ensure_gguf_prepared(
                        root, root / "shard1.gguf", build, prepare_mtp=True, out_base=root,
                    )

    def test_llamacpp_subprocess_calls_specify_utf8_replace(self) -> None:
        with isolated_env() as root:
            fake_bin = root / "llama-server.exe"
            fake_bin.write_bytes(b"stub")
            with mock.patch.object(
                llamacpp_engine.subprocess, "run",
                return_value=mock.Mock(stdout="version: b13895\n", stderr="", returncode=0),
            ) as run:
                llamacpp_engine._version_cache.clear()
                llamacpp_engine.llama_server_version(fake_bin)
                llamacpp_engine.server_help(fake_bin, "vulkan")
                llamacpp_engine.resolve_ggml_device(fake_bin, {"name": "AMD Radeon RX 6800 XT"}, "vulkan")
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list:
                self.assertEqual(call.kwargs.get("encoding"), "utf-8")
                self.assertEqual(call.kwargs.get("errors"), "replace")


if __name__ == "__main__":
    unittest.main()
