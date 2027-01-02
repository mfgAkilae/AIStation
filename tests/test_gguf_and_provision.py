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

from ai_station import catalog, gguf_meta, provision
from ai_station.config import Config
from ai_station.engines import basalt as basalt_engine
from ai_station.engines import basalt_ista
from ai_station.engines import q27 as q27_engine
from ai_station.engines import qwen4 as qwen4_engine
from ai_station.engines.runtime_download import (
    TargetExists,
    download_file_resumable,
    publish_no_replace,
    replace_dir_with_retry,
    set_aside,
)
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

    def test_split_parts_are_only_models_when_complete(self) -> None:
        meta = {"general.architecture": "llama", "general.name": "Split"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gguf(root / "whole.gguf", meta)
            _write_synthetic_gguf(root / "full-00001-of-00002.gguf", meta)
            _write_synthetic_gguf(root / "full-00002-of-00002.gguf", {"split.no": 1})
            _write_synthetic_gguf(root / "half-00001-of-00002.gguf", meta)
            _write_synthetic_gguf(root / "renamed-second-part.gguf", {"split.no": 1})
            lib = gguf_meta.scan_local_library([root])
            self.assertEqual({m["filename"] for m in lib.models}, {"whole.gguf", "full-00001-of-00002.gguf"})
            # Curated models that combine single parts still find them.
            self.assertTrue(lib.find_file_match("half-00001-of-00002.gguf"))
            self.assertTrue(lib.find_file_match("renamed-second-part.gguf"))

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
                # Old 0.6.2-station1 provides Python/vendor sidecar, but satisfies neither v0.7.3 nor LOOP_BUILD (station3)
                self.assertEqual(basalt_engine.find_py_env(own), old_rt)
                self.assertIsNone(basalt_engine.find_runtime(own, need_loop=False))
                self.assertIsNone(basalt_engine.find_runtime(own, need_loop=True))

                cfg_loop = Config(storage_dir=str(own), basalt_loop="t3", scan_dirs=[])
                card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 28000.0}
                items_loop = provision.build_catalog(cfg_loop, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                basalt_item_loop = next(i for i in items_loop if i["id"] == "qwen4-basalt")
                self.assertFalse(basalt_item_loop["engine_ready"])

                downloaded_urls: list[str] = []

                def fake_download(url: str, dest: Path, expected_sha: str, progress, cancelled) -> None:
                    downloaded_urls.append(url)
                    if dest.name.endswith(".zip"):
                        with zipfile.ZipFile(dest, "w") as zf:
                            prefix = "basalt-0.8.0-loop1/" if "0.8.0" in url else ""
                            zf.writestr(prefix + "bin/" + ("basalt.exe" if os.name == "nt" else "basalt"), b"new")
                            zf.writestr(prefix + "serve/server.py", "# new")
                            if "station3" in url:
                                zf.writestr("vendor/numpy/__init__.py", "")
                                if os.name == "nt":
                                    zf.writestr("python/python.exe", b"py")
                    else:
                        import io
                        import tarfile
                        with tarfile.open(dest, "w:gz") as tf:
                            for rel, data in (("basalt-0.8.0-loop1/bin/basalt", b"new"), ("basalt-0.8.0-loop1/serve/server.py", b"# new")):
                                ti = tarfile.TarInfo(rel)
                                ti.size = len(data)
                                tf.addfile(ti, io.BytesIO(data))

                # Upstream Basalt reuses old_rt's Python/vendor sidecar and runs everything except Looped-Qwen4.
                with mock.patch.object(basalt_engine, "download_verified", side_effect=fake_download):
                    installed = basalt_engine.install(own, None, lambda: False, lambda _m: None, need_loop=False)
                plat = "windows" if os.name == "nt" else "linux"
                self.assertEqual(installed, own / "engine" / basalt_engine.BUILD)
                self.assertEqual(downloaded_urls, [f"{basalt_engine.RELEASE}/{basalt_engine.ARCHIVE_NAMES[plat]}"])
                self.assertEqual(basalt_engine.find_runtime(own, need_loop=False), installed)
                self.assertIsNone(basalt_engine.find_runtime(own, need_loop=True))

                cfg_multi = Config(storage_dir=str(own), basalt_loop="off", slots=4, scan_dirs=[])
                items_multi = provision.build_catalog(cfg_multi, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                self.assertTrue(next(i for i in items_multi if i["id"] == "qwen4-basalt")["engine_ready"])
                self.assertTrue(next(i for i in items_multi if i["id"] == "qwen4-basalt-mxfp8")["engine_ready"])
                items_loop = provision.build_catalog(cfg_loop, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                self.assertFalse(next(i for i in items_loop if i["id"] == "qwen4-basalt")["engine_ready"])

                # Loop adds our patched build beside it. Everything else stays on the newer upstream release.
                with mock.patch.object(basalt_engine, "download_verified", side_effect=fake_download):
                    installed_loop = basalt_engine.install(own, None, lambda: False, lambda _m: None, need_loop=True)
                self.assertEqual(installed_loop, own / "engine" / basalt_engine.LOOP_BUILD)
                self.assertEqual(downloaded_urls[1:], [f"{basalt_engine.LOOP_RELEASE}/{basalt_engine.LOOP_ARCHIVE_NAMES[plat]}"])
                self.assertEqual(basalt_engine.find_runtime(own, need_loop=True), installed_loop)
                self.assertEqual(basalt_engine.find_runtime(own, need_loop=False), installed)
                items_loop2 = provision.build_catalog(cfg_loop, card, host_ram_gib=64.0, avail_ram_gib=50.0)
                self.assertTrue(next(i for i in items_loop2 if i["id"] == "qwen4-basalt")["engine_ready"])
                self.assertTrue(next(i for i in items_loop2 if i["id"] == "qwen4-basalt-ista-iq3xxs")["engine_ready"])
                self.assertTrue(next(i for i in items_loop2 if i["id"] == "qwen4-basalt-mxfp8")["engine_ready"])

    def test_basalt_gets_cublas_unless_the_system_has_it(self) -> None:
        prefix = Path("prefix")
        for platform, installed, system, missing in (
            ("posix", None, False, True), ("posix", None, True, False), ("posix", "server", False, False),
            ("nt", None, True, True), ("nt", "server", False, False),
        ):
            with mock.patch.object(qwen4_engine, "find_executable", return_value=installed), \
                 mock.patch.object(qwen4_engine, "_system_cublas", return_value=system), \
                 mock.patch.object(qwen4_engine.os, "name", platform):
                self.assertEqual(qwen4_engine.cublas_missing(prefix), missing, (platform, installed, system))

    def test_basalt_ista_zero_copy_reuse_and_conversion_hook(self) -> None:
        with isolated_env() as root:
            own = root / "own"
            rt073 = own / "engine" / basalt_engine.BUILD
            (rt073 / "bin").mkdir(parents=True)
            (rt073 / "serve").mkdir(parents=True)
            (rt073 / "vendor" / "numpy").mkdir(parents=True)
            (rt073 / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")).write_bytes(b"bin")
            (rt073 / "serve" / "server.py").write_text("# srv", encoding="utf-8")
            (rt073 / "vendor" / "numpy" / "__init__.py").write_text("", encoding="utf-8")
            if os.name == "nt":
                (rt073 / "python").mkdir(parents=True)
                (rt073 / "python" / "python.exe").write_bytes(b"py")

            ista_dir = own / "models" / qwen4_engine.ISTA_DIR
            ista_dir.mkdir(parents=True)
            s1 = ista_dir / qwen4_engine.ISTA_IQ3_BASE
            s2 = ista_dir / qwen4_engine.ISTA_PLE_Q8
            mm = ista_dir / qwen4_engine.ISTA_VISION
            s1.write_bytes(b"s1")
            s2.write_bytes(b"s2")
            mm.write_bytes(b"mm")
            base_pack = own / "models" / basalt_engine.PACK_DIR / basalt_engine.MXFP8_PACK
            base_pack.parent.mkdir(parents=True)
            base_pack.write_bytes(b"mxfp8")

            cfg = Config(storage_dir=str(own), scan_dirs=[], vision=False)
            fake_sibs = {"qwen_prefixes": [], "llama_bin_roots": [], "model_dirs": []}
            src_lookup = {qwen4_engine.ISTA_IQ3_BASE: s1, qwen4_engine.ISTA_PLE_Q8: s2, qwen4_engine.ISTA_VISION: mm}

            def fake_find_prof(_own_models, _key, fname, library=None):
                return src_lookup.get(fname)

            converted_calls: list[dict] = []

            def fake_convert(py_exe, vendor_dir, basalt_root, shard1, shard2, out_path, **kw):
                converted_calls.append({
                    "py_exe": py_exe, "vendor_dir": vendor_dir, "basalt_root": basalt_root,
                    "shard1": shard1, "shard2": shard2, "out_path": out_path, **kw,
                })
                out_path.write_bytes(b"converted")
                return out_path

            fake_conv_root = own / "engine" / basalt_engine.V0100_CONVERTER_BUILD
            with (
                mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=fake_sibs),
                mock.patch.object(basalt_engine, "install_v0100_converter", return_value=fake_conv_root) as install_conv,
                mock.patch.object(qwen4_engine, "find_profile_file", side_effect=fake_find_prof),
                mock.patch.object(qwen4_engine, "find_executable", return_value=own / "engine" / "llama-server.exe"),
                mock.patch.object(basalt_engine, "find_base_pack_for_graft", return_value=base_pack),
                mock.patch.object(basalt_ista, "convert_via_basalt_python", side_effect=fake_convert),
                mock.patch.object(provision, "download_file_resumable", side_effect=AssertionError("Should not download")),
            ):
                chk = provision.check_installation(cfg, "qwen4-basalt-ista-iq3xxs", "cuda")
                self.assertFalse(chk["ready"])
                self.assertTrue(chk["engine_ready"])
                self.assertEqual(chk["missing_gb"], 0.0)
                self.assertEqual([m["key"] for m in chk["missing"]], ["basalt_ista_pack"])

                provision.provision_model(cfg, "qwen4-basalt-ista-iq3xxs", "cuda")
                install_conv.assert_called_once()
                self.assertEqual(len(converted_calls), 1)
                c = converted_calls[0]
                self.assertEqual(c["basalt_root"], fake_conv_root)
                self.assertEqual(c["shard1"], s1)
                self.assertEqual(c["shard2"], s2)
                self.assertEqual(c["mmproj_path"], mm)
                self.assertEqual(c["base_pack"], base_pack)
                self.assertTrue(str(c["script_path"]).endswith("basalt_ista.py"))
                self.assertEqual(c["out_path"].name, basalt_engine.ISTA_IQ3_PACK)

    def test_windows_basalt_engine_ready_requires_cublas13(self) -> None:
        with isolated_env() as root:
            own = root / "own"
            rt = own / "engine" / basalt_engine.BUILD
            (rt / "bin").mkdir(parents=True)
            (rt / "serve").mkdir(parents=True)
            (rt / "vendor" / "numpy").mkdir(parents=True)
            (rt / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")).write_bytes(b"bin")
            (rt / "serve" / "server.py").write_text("# srv", encoding="utf-8")
            (rt / "vendor" / "numpy" / "__init__.py").write_text("", encoding="utf-8")
            if os.name == "nt":
                (rt / "python").mkdir(parents=True)
                (rt / "python" / "python.exe").write_bytes(b"py")

            cfg = Config(storage_dir=str(own), scan_dirs=[])
            fake_sibs = {"qwen_prefixes": [], "llama_bin_roots": [], "model_dirs": []}
            with (
                mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=fake_sibs),
                mock.patch.object(qwen4_engine, "discover_sibling_assets", return_value=fake_sibs),
                mock.patch.object(qwen4_engine, "find_executable", return_value=None),
                mock.patch.object(qwen4_engine, "_system_cublas", return_value=False),
                mock.patch.object(provision.os, "name", "nt"),
                mock.patch.object(qwen4_engine.os, "name", "nt"),
                mock.patch.object(provision.shutil, "which", return_value=None),
            ):
                chk = provision.check_installation(cfg, "qwen4-basalt", "cuda")
                self.assertFalse(chk["engine_ready"])
                self.assertGreaterEqual(chk["missing_bytes"], qwen4_engine.RUNTIME_BYTES)

                # Explicit cublas_missing=True mock is respected even if _system_cublas is True
                with (
                    mock.patch.object(qwen4_engine, "_system_cublas", return_value=True),
                    mock.patch.object(qwen4_engine, "cublas_missing", return_value=True),
                ):
                    self.assertFalse(provision.resolve_model_assets(cfg, "qwen4-basalt")["engine_ready"])

                # cuBLAS 13 DLLs on Windows PATH satisfy the dependency
                with mock.patch.object(provision.shutil, "which", side_effect=lambda dll: f"C:\\CUDA\\{dll}"):
                    self.assertTrue(provision.resolve_model_assets(cfg, "qwen4-basalt")["engine_ready"])

                # cuBLAS 13 DLLs bundled in rt/bin satisfy the dependency
                (rt / "bin" / "cublas64_13.dll").write_bytes(b"dll")
                (rt / "bin" / "cublasLt64_13.dll").write_bytes(b"dll")
                self.assertTrue(provision.resolve_model_assets(cfg, "qwen4-basalt")["engine_ready"])

    def test_q27_provision_uses_download_repo_and_two_arg_progress(self) -> None:
        with isolated_env() as root:
            cfg = Config(storage_dir=str(root), q27_spec="dspine", spec_enabled=True, scan_dirs=[])
            calls: list[tuple[str, str, Path]] = []
            progress_events: list[tuple[str, int, int, str]] = []

            def fake_download_repo(repo, rev, target, progress=None, log=None, cancelled=None, **_kw):
                calls.append((repo, rev, target))
                if progress:
                    progress(50, 100)  # real 2-arg signature

            with (
                mock.patch.object(q27_engine, "find_runtime", return_value=root / "rt"),
                mock.patch.object(q27_engine, "find_checkpoint_dir", return_value=None),
                mock.patch.object(q27_engine, "download_repo", side_effect=fake_download_repo),
                mock.patch.object(provision, "check_installation", return_value={"ready": True}),
            ):
                res = provision.provision_model(
                    cfg, "qwen38-gittensor", "cuda",
                    progress_cb=lambda step, d, t, detail: progress_events.append((step, d, t, detail)),
                )
            self.assertTrue(res["ready"])
            self.assertEqual(len(calls), 2)  # target + drafter
            self.assertEqual([e[0] for e in progress_events], ["model", "drafter"])

    def test_corrupt_gguf_is_set_aside_never_reused_or_marked_verified(self) -> None:
        with isolated_env() as root:
            cfg = Config(storage_dir=str(root), scan_dirs=[])
            art_key = "test_corrupt_art"
            good_bytes = b"valid-gguf-payload"
            bad_bytes = b"XXXXX-gguf-payload"
            good_sha = hashlib.sha256(good_bytes).hexdigest()
            fake_art = {
                "repo": "example/test",
                "rev": "main",
                "remote": "sample.gguf",
                "local": "sample.gguf",
                "bytes": len(good_bytes),
                "sha256": good_sha,
            }
            dest = cfg.resolved_models_dir() / "sample.gguf"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bad_bytes)

            # 1. Direct download_file_resumable(reuse=True) must NOT reuse a same-size corrupt file
            with mock.patch("ai_station.engines.runtime_download._stream_to_part") as stream_mock:
                stream_mock.side_effect = RuntimeError("forced-download-reached")
                with self.assertRaisesRegex(RuntimeError, "forced-download-reached"):
                    download_file_resumable(
                        "https://example.invalid/sample.gguf",
                        dest,
                        expected_bytes=len(good_bytes),
                        expected_sha256=good_sha,
                        reuse=True,
                    )

            # 2. download_gguf_artifact sets corrupt file aside (.old) and downloads fresh
            def fake_dl(url, target_path, *, expected_bytes=None, expected_sha256=None, reuse=True, **_kw):
                self.assertFalse(reuse)
                self.assertFalse(target_path.exists())
                target_path.write_bytes(good_bytes)
                return target_path

            with (
                mock.patch.dict(catalog.ALL_ARTIFACTS, {art_key: fake_art}),
                mock.patch.object(provision, "download_file_resumable", side_effect=fake_dl),
            ):
                out = provision.download_gguf_artifact(cfg, art_key)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), good_bytes)
            self.assertTrue((dest.with_name("sample.gguf.old")).is_file())
            self.assertEqual(provision.checksum_state(dest, good_sha), "ok")

            # 3. TargetExists on a corrupt file must raise and keep it marked bad across restarts
            bad_dest = cfg.resolved_models_dir() / "race.gguf"
            bad_art = dict(fake_art, local="race.gguf")
            with (
                mock.patch.dict(catalog.ALL_ARTIFACTS, {"test_race": bad_art}),
                mock.patch.object(provision, "download_file_resumable", side_effect=lambda *_a, **_kw: (bad_dest.write_bytes(bad_bytes), (_ for _ in ()).throw(TargetExists("exists")))[1]),
            ):
                with self.assertRaises(RuntimeError):
                    provision.download_gguf_artifact(cfg, "test_race")
            self.assertTrue(provision.known_bad(bad_dest))
            # Simulate process restart: _VERIFIED_CACHE cleared -> known_bad must still reload ok=False from disk
            provision._VERIFIED_CACHE = None
            provision._VERIFIED_CACHE_PATH = None
            self.assertTrue(provision.known_bad(bad_dest))

    def test_replace_dir_with_retry_preserves_old_target_and_retries_permission_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "q27"
            target.mkdir()
            (target / "old.txt").write_text("old", encoding="utf-8")
            staging = root / "q27.new"
            staging.mkdir()
            (staging / "new.txt").write_text("new", encoding="utf-8")

            attempts = {"n": 0}
            orig_rename = Path.rename

            def flaky_rename(self_path: Path, dst: Path):
                if self_path == staging and attempts["n"] < 2:
                    attempts["n"] += 1
                    raise PermissionError("Defender scan lock")
                return orig_rename(self_path, dst)

            with mock.patch.object(Path, "rename", autospec=True, side_effect=flaky_rename):
                kept = replace_dir_with_retry(staging, target, retries=5, delay=0.01)

            self.assertEqual(attempts["n"], 2)
            self.assertIsNotNone(kept)
            self.assertTrue((kept / "old.txt").is_file())
            self.assertTrue((target / "new.txt").is_file())


if __name__ == "__main__":
    unittest.main()
