"""Tests for synthetic GGUF v3 parsing, local pairing, non-destructive publish, and checksum store."""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from ai_station import gguf_meta, provision
from ai_station.config import Config
from ai_station.engines import basalt as basalt_engine
from ai_station.engines.runtime_download import TargetExists, publish_no_replace, set_aside
from tests.isolation import isolated_env


def _write_synthetic_gguf(path: Path, kv_pairs: dict) -> None:
    """Write a minimal valid GGUF v3 header with string/uint32 metadata."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)          # version 3
    buf += struct.pack("<Q", 0)          # n_tensors = 0
    buf += struct.pack("<Q", len(kv_pairs))
    for k, v in kv_pairs.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(v, int):
            buf += struct.pack("<I", 4) + struct.pack("<I", v)
    path.write_bytes(bytes(buf))


class GgufAndProvisionTests(unittest.TestCase):
    def test_synthetic_gguf_gemma4_and_mtp_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_p = root / "MyCustom-Gemma4-31B-Q4_K_M.gguf"
            draft_p = root / "mtp-gemma-4-31B-it-Q8_0.gguf"
            mm_p = root / "mmproj-gemma-4-31B-BF16.gguf"

            _write_synthetic_gguf(model_p, {
                "general.architecture": "gemma4",
                "general.name": "MyCustom Gemma 4 31B",
                "gemma4.embedding_length": 5376,
                "gemma4.block_count": 60,
                "gemma4.context_length": 262144,
                "gemma4.attention.head_count_kv": 16,
                "gemma4.attention.sliding_window": 1024,
            })
            _write_synthetic_gguf(draft_p, {
                "general.architecture": "gemma4-assistant",
                "general.name": "MTP 31B",
                "gemma4-assistant.embedding_length": 5376,
            })
            _write_synthetic_gguf(mm_p, {
                "general.architecture": "clip",
                "general.name": "mmproj-31b",
            })

            lib = gguf_meta.scan_local_library([root])
            self.assertEqual(len(lib.models), 1)
            self.assertEqual(len(lib.drafters), 1)
            self.assertEqual(len(lib.mmprojs), 1)
            m = lib.models[0]
            self.assertEqual(m["architecture"], "gemma4")
            self.assertEqual(lib.best_drafter_for(m)["filename"], draft_p.name)
            self.assertEqual(lib.best_mmproj_for(m)["filename"], mm_p.name)

    def test_non_destructive_publish_and_set_aside(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "part.tmp"
            dst = root / "final.gguf"
            src.write_bytes(b"new-bytes")
            publish_no_replace(src, dst)
            self.assertEqual(dst.read_bytes(), b"new-bytes")

            src2 = root / "part2.tmp"
            src2.write_bytes(b"should-not-overwrite")
            with self.assertRaises(TargetExists):
                publish_no_replace(src2, dst)
            self.assertEqual(dst.read_bytes(), b"new-bytes")

            moved = set_aside(dst)
            self.assertIsNotNone(moved)
            self.assertTrue(moved.is_file())
            self.assertFalse(dst.exists())

    def test_persistent_checksum_store(self) -> None:
        with isolated_env() as root:
            f = root / "sample.gguf"
            f.write_bytes(b"hello-ai-station")
            sha = hashlib.sha256(b"hello-ai-station").hexdigest()
            self.assertEqual(provision.checksum_state(f, sha), "unverified")
            self.assertTrue(provision.verify_artifact_file(f, {"sha256": sha}))
            self.assertEqual(provision.checksum_state(f, sha), "ok")
            self.assertFalse(provision.known_bad(f))

            bad_f = root / "corrupt.gguf"
            bad_f.write_bytes(b"corrupted")
            self.assertFalse(provision.verify_artifact_file(bad_f, {"sha256": sha}))
            self.assertTrue(provision.known_bad(bad_f))

    def test_basalt_install_and_catalog_respect_need_loop(self) -> None:
        with isolated_env() as root:
            own = root / "own"
            sib = root / "sibling-qwen"
            old_rt = sib / "engine" / "basalt-0.6.2-4dbca9ce-station1"
            (old_rt / "bin").mkdir(parents=True)
            (old_rt / "serve").mkdir(parents=True)
            (old_rt / "vendor" / "numpy").mkdir(parents=True)
            (old_rt / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")).write_bytes(b"old")
            (old_rt / "serve" / "server.py").write_text("# old", encoding="utf-8")
            (old_rt / "vendor" / "numpy" / "__init__.py").write_text("", encoding="utf-8")
            if os.name == "nt":
                (old_rt / "python").mkdir(parents=True)
                (old_rt / "python" / "python.exe").write_bytes(b"py")

            fake_sibs = {"qwen_prefixes": [sib], "llama_bin_roots": [], "model_dirs": []}
            with mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=fake_sibs):
                self.assertEqual(basalt_engine.find_runtime(own, need_loop=False), old_rt)
                self.assertIsNone(basalt_engine.find_runtime(own, need_loop=True))

                cfg_loop = Config(storage_dir=str(own), basalt_loop="t3", scan_dirs=[])
                card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 28000.0}
                items_loop = provision.build_catalog(cfg_loop, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                basalt_item_loop = next(i for i in items_loop if i["id"] == "qwen4-basalt")
                self.assertFalse(basalt_item_loop["engine_ready"])

                cfg_off = Config(storage_dir=str(own), basalt_loop="off", slots=1, scan_dirs=[])
                items_off = provision.build_catalog(cfg_off, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                basalt_item_off = next(i for i in items_off if i["id"] == "qwen4-basalt")
                self.assertTrue(basalt_item_off["engine_ready"])

                # Multi-slot (slots > 1) requires the pinned station3 build too (fixes turns-mode graph thrashing & batch_rows=12)
                cfg_multi = Config(storage_dir=str(own), basalt_loop="off", slots=4, scan_dirs=[])
                items_multi = provision.build_catalog(cfg_multi, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                basalt_item_multi = next(i for i in items_multi if i["id"] == "qwen4-basalt")
                self.assertFalse(basalt_item_multi["engine_ready"])

                # Installing with need_loop=True must download BUILD rather than returning station1
                downloaded_urls: list[str] = []

                def fake_download(url: str, dest: Path, expected_sha: str, progress, cancelled) -> None:
                    downloaded_urls.append(url)
                    with zipfile.ZipFile(dest, "w") as zf:
                        zf.writestr("bin/" + ("basalt.exe" if os.name == "nt" else "basalt"), b"new")
                        zf.writestr("serve/server.py", "# new")
                        zf.writestr("vendor/numpy/__init__.py", "")
                        if os.name == "nt":
                            zf.writestr("python/python.exe", b"py")

                with mock.patch.object(basalt_engine, "download_verified", side_effect=fake_download):
                    installed = basalt_engine.install(own, None, lambda: False, lambda _m: None, need_loop=True)
                self.assertEqual(installed, own / "engine" / basalt_engine.BUILD)
                self.assertEqual(len(downloaded_urls), 1)
                self.assertIn(basalt_engine.BUILD, downloaded_urls[0])
                self.assertEqual(basalt_engine.find_runtime(own, need_loop=True), installed)


if __name__ == "__main__":
    unittest.main()
