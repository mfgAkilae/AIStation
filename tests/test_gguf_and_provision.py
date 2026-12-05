"""Tests for synthetic GGUF v3 parsing, local pairing, non-destructive publish, and checksum store."""

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from ai_station import gguf_meta, provision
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


if __name__ == "__main__":
    unittest.main()
