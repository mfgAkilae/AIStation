"""Exercise release discovery, side-by-side runtime selection and update policy."""

import hashlib
import io
import json
import os
import threading
import unittest
import zipfile
from unittest.mock import patch

from ai_station import engine_releases as feeds, engine_updates as updates
from ai_station.config import Config
from ai_station.engines import basalt, llamacpp, qwen4, strata, runtime_store as store
from tests.isolation import isolated_env


def release(tag, *names):
    return {"tag_name": tag, "assets": [
        {"name": name, "digest": "sha256:" + "1" * 64, "size": 20} for name in names
    ]}


class DiscoveryTests(unittest.TestCase):
    def test_numeric_rolling_tags_skip_incomplete_or_unverified_cuda_pairs(self):
        for windows, suffix, cuda in [
            (True, "win-cuda-13.5-x64.zip", "cudart-llama-bin-"),
            (False, "ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b100-bin-"),
        ]:
            good = release("b100", "llama-b100-bin-" + suffix, cuda + suffix)
            good["prerelease"] = True
            broken = release("b101", "llama-b101-bin-" + suffix, cuda + suffix)
            broken["assets"][0]["digest"] = None
            with patch.object(feeds, "WIN", windows), patch.object(feeds, "SUFFIX", "zip" if windows else "tar.gz"):
                result = feeds.llama_release("cuda", [release("latest"), broken, good, release("b99")])
                self.assertEqual(result.version, "b100")
                self.assertEqual(len(result.assets), 2)
                with self.assertRaises(ValueError):
                    feeds.llama_release("cuda", [broken])

    def test_basalt_and_loop_are_separate_and_require_digests(self):
        asset = f"basalt-v0.8.0-{feeds.PLATFORM}-x64.{feeds.SUFFIX}"
        row = release("v0.8.0", asset)
        with patch.object(feeds, "_json", return_value=row):
            self.assertEqual(feeds.basalt_release().version, "0.8.0")
            row["assets"][0]["digest"] = "sha256:bad"
            with self.assertRaises(ValueError):
                feeds.basalt_release()
        builds = [release(f"runtime-basalt-0.8.0-loop{i}", f"basalt-0.8.0-loop{i}-{feeds.PLATFORM}-x64.{feeds.SUFFIX}")
                  for i in [9, 10]]
        with patch.object(feeds, "_json", return_value=builds):
            self.assertEqual(feeds.loop_release().version, "0.8.0-loop10")

    def test_strata_feed_matches_gpu_pair_and_rejects_foreign_urls(self):
        pkg = strata.ENGINE_PACKAGES[(feeds.PLATFORM, "cuda", "cuda13")]
        plat = pkg["platform_tag"]
        control = {"platform": plat, "url": f"strata-control-0.2.1-{plat}.{feeds.SUFFIX}",
                   "size": 12, "sha256": "1" * 64}
        shape = dict(control, shape="q4_lite", variant="cuda13", backend="cuda", version="0.2.0",
                     url=f"https://github.com/Niko1221/Strata/releases/download/v0.3.0/strata-q4-lite-0.2.0-{plat}-cuda-cuda13.tar.gz")
        data = {"control": {"version": "0.2.1", "packages": [control]},
                "shape_engines": {"packages": [dict(shape, variant="cuda12"), shape]}}
        with patch.object(feeds, "_latest", return_value=release("v0.3.1", "strata-feed.json")), \
                patch.object(feeds, "_json", return_value=data):
            found = feeds.strata_release(pkg)
            self.assertEqual(found.version, "0.2.1-0.2.0")
            self.assertEqual(found.assets[1].url, shape["url"])
            shape["url"] = shape["url"].replace("github.com", "example.org")
            with self.assertRaises(ValueError):
                feeds.strata_release(pkg)
        self.assertFalse(updates._newer("strata-cuda-cuda13", "0.2.1-0.1.9", "0.2.0-0.2.0"))

    def test_strata_feed_picks_highest_semver_for_cuda_and_hip(self):
        cuda_pkg = strata.ENGINE_PACKAGES[(feeds.PLATFORM, "cuda", "cuda13")]
        hip_pkg = strata.ENGINE_PACKAGES[(feeds.PLATFORM, "hip", "rx9070")]
        plat = cuda_pkg["platform_tag"]
        control = {"platform": plat, "url": f"strata-control-0.1.83-{plat}.{feeds.SUFFIX}",
                   "size": 12, "sha256": "1" * 64}

        def entry(backend, variant, version, tag=None, features=None):
            name = "-".join(filter(None, ("strata-q4-lite", version, plat, backend, variant))) + ".tar.gz"
            url = name if tag is None else f"https://github.com/Niko1221/Strata/releases/download/{tag}/{name}"
            row = {"platform": plat, "shape": "q4_lite", "backend": backend, "variant": variant,
                   "version": version, "url": url, "size": 12, "sha256": "2" * 64}
            if features is not None:
                row["features"] = features
            return row

        # On Windows, upstream ships one AMD package for all cards and names no variant.
        hip_variant = "" if feeds.WIN else "rx9070"
        data = {
            "control": {"version": "0.1.83", "packages": [control]},
            "shape_engines": {"packages": [
                entry("cuda", "cuda13", "0.1.83", features=["strata_on_main", "strata_q4s_tier"]),
                entry("cuda", "cuda13", "0.1.77", tag="v0.2.29"),
                entry("cuda", "cuda13", "0.1.79", tag="v0.2.30"),
                entry("hip", "rx9070", "0.1.76", tag="v0.2.28"),
                entry("hip", hip_variant, "0.1.89", tag="v0.2.37", features=["strata_on_main"]),
            ]},
        }
        with patch.object(feeds, "_latest", return_value=release("v0.2.33", "strata-feed.json")), \
                patch.object(feeds, "_json", return_value=data):
            cuda_found = feeds.strata_release(cuda_pkg)
            self.assertEqual(cuda_found.version, "0.1.83-0.1.83")
            self.assertIn("/v0.2.33/strata-q4-lite-0.1.83-", cuda_found.assets[1].url)
            hip_found = feeds.strata_release(hip_pkg)
            self.assertEqual(hip_found.version, "0.1.83-0.1.89")
            suffix = "hip.tar.gz" if feeds.WIN else "hip-rx9070.tar.gz"
            self.assertTrue(hip_found.assets[1].url.endswith(f"/v0.2.37/strata-q4-lite-0.1.89-{plat}-{suffix}"))

    def test_llama_rocm_release_selects_rocm_10_asset(self):
        plat = "win" if feeds.WIN else "ubuntu"
        rocm_name = f"llama-b13440-bin-{plat}-rocm-10.0-x64.{feeds.SUFFIX}"
        releases = [
            release("b13435", f"llama-b13435-bin-{plat}-rocm-10.0-x64.{feeds.SUFFIX}"),
            release("b13440", f"llama-b13440-bin-{plat}-vulkan-x64.{feeds.SUFFIX}", rocm_name),
        ]
        found = feeds.llama_release("rocm", releases)
        self.assertEqual(found.version, "b13440")
        self.assertEqual([a.name for a in found.assets], [rocm_name])

    def test_nvfp4_release_prefers_aistation_and_falls_back_to_qwenstation(self):
        tail = ("win" if feeds.WIN else "linux") + "-x64." + feeds.SUFFIX
        cudart = "cudart-llama-bin-win-cuda-13.5-x64.zip" if feeds.WIN else "cudart-llama-b13435-bin-ubuntu-cuda-13.5-x64.tar.gz"
        cudart_old = "cudart-llama-bin-win-cuda-13.5-x64.zip" if feeds.WIN else "cudart-llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz"

        def fake_json(url, digest="", *, account=None):
            if "mfgAkilae/AIStation" in url:
                return [release("runtime-llama-b13435-nvfp4kv", f"llama-b13435-nvfp4kv-{tail}")]
            if "ggml-org/llama.cpp/releases/tags/b13435" in url:
                return release("b13435", cudart)
            raise AssertionError(url)

        with patch.object(feeds, "_json", side_effect=fake_json):
            found = feeds.nvfp4_release()
        self.assertEqual(found.version, "b13435")
        self.assertIn("mfgAkilae/AIStation/releases/download/runtime-llama-b13435-nvfp4kv/", found.assets[0].url)

        def fake_fallback(url, digest="", *, account=None):
            if "mfgAkilae/AIStation" in url:
                return []
            if "mfgAkilae/QwenStation" in url:
                return [release("v3.0.0-q27.10", f"llama-b12977-nvfp4kv-{tail}")]
            if "ggml-org/llama.cpp/releases/tags/b12977" in url:
                return release("b12977", cudart_old)
            raise AssertionError(url)

        with patch.object(feeds, "_json", side_effect=fake_fallback):
            fb = feeds.nvfp4_release()
        self.assertEqual(fb.version, "b12977")
        self.assertIn("mfgAkilae/QwenStation/", fb.assets[0].url)


class EarlierBuildTests(unittest.TestCase):
    def test_older_llama_builds_stay_usable_and_report_their_real_version(self):
        with isolated_env() as root:
            cfg = Config(storage_dir=str(root / "s"))
            exe = "llama-server.exe" if os.name == "nt" else "llama-server"
            prefix, bins = cfg.resolved_work_dir(), cfg.resolved_bin_dir()
            old = [prefix / "engine/llama-b9999-nvfp4kv", prefix / "engine/llama-b13435-nvfp4kv", bins / "b13435-vulkan"]
            for folder in old:
                folder.mkdir(parents=True)
                (folder / exe).write_bytes(b"x")
            with patch.object(llamacpp, "discover_sibling_assets", return_value={"llama_bin_roots": []}), \
                    patch.object(qwen4, "discover_sibling_assets", return_value={"qwen_prefixes": []}):
                self.assertEqual(qwen4.find_executable(prefix).parent, old[1])
                self.assertEqual(updates._installed(cfg, "llama-nvfp4", None), "b13435")
                self.assertEqual(llamacpp.find_llama_server(cfg, "vulkan").parent, old[2])
                self.assertEqual(updates._installed(cfg, "llama-vulkan", None), "b13435")
                current = prefix / "engine" / f"llama-{qwen4.RUNTIME}"
                current.mkdir()
                (current / exe).write_bytes(b"x")
                self.assertEqual(updates._installed(cfg, "llama-nvfp4", None), qwen4.BUILD)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        env = isolated_env()
        self.root = env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        self.config = Config(storage_dir=str(self.root), scan_dirs=[])
        self.manager = updates.EngineUpdates(self.config, lambda: None, lambda: None)
        self.manager.seen = store.generation
        self.key = "llama-vulkan"
        self.exe = "llama-server.exe" if os.name == "nt" else "llama-server"

    def test_verified_activation_switches_ista_and_generic_but_preserves_custom_path(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("build/" + self.exe, b"server")
        data = buf.getvalue()
        asset = feeds.Asset("https://example.org/build.zip", hashlib.sha256(data).hexdigest(), len(data))
        new = feeds.Release("b20000", (asset,))
        original = llamacpp.backend_bin_dir(self.config, "vulkan") / self.exe
        original.parent.mkdir(parents=True)
        original.write_bytes(b"old")
        self.assertEqual(llamacpp.installed_server(self.config, "vulkan"), original)
        m = self.manager
        m.rows[self.key] = {"id": self.key}
        m.releases[self.key] = new
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)) as http, \
                patch.object(llamacpp, "llama_server_version", return_value="1.1.1-dev (build 20000, commit abc)"):
            http.return_value.headers = {}
            m._activate(self.key)
        server = llamacpp.installed_server(self.config, "vulkan")
        self.assertEqual(server.read_bytes(), b"server")
        self.assertEqual(server, qwen4.find_executable(self.root, key="qwen4-ista-iq3xxs", backend="vulkan"))
        self.config.llama_server_bin = str(original)
        self.assertEqual(llamacpp.find_llama_server(self.config), original)
        self.config.llama_server_bin = ""
        m._run("auto", self.key, False, True)
        self.assertTrue(store.read(self.root, self.key)["auto"])
        m._run("rollback", self.key, False, None)
        self.assertFalse(store.read(self.root, self.key)["auto"])
        self.assertEqual(llamacpp.installed_server(self.config, "vulkan"), original)
        self.assertEqual(original.read_bytes(), b"old")
        self.assertTrue(server.exists())

    def test_failed_or_cancelled_download_preserves_selection(self):
        store.save(self.root, self.key, {"active": "b14567-123456789abc"})
        m = self.manager
        m.rows[self.key] = {}
        m.releases[self.key] = feeds.Release("b20000", (feeds.Asset("https://example.org/a.zip", "0" * 64, 3),))
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad")) as http:
            http.return_value.headers = {}
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m._activate(self.key)
        m.cancel.set()
        with self.assertRaises(InterruptedError):
            m._activate(self.key)
        self.assertEqual(store.read(self.root, self.key)["active"], "b14567-123456789abc")

    def test_auto_requires_opt_in_installed_newer_and_periodic_check(self):
        m = self.manager
        store.save(self.root, self.key, {"auto": True})
        store.save(self.root, "basalt", {"auto": True})
        latest = feeds.Release("b20000", ())
        with patch.object(feeds, "_json", return_value=[]), patch.object(feeds, "llama_release", return_value=latest), \
                patch.object(feeds, "basalt_release", return_value=feeds.Release("0.8.0", ())), \
                patch.object(updates, "_installed", side_effect=lambda c, k, p: "b15000" if k.startswith("llama-") else ""), \
                patch.object(m, "_activate") as activate:
            m._check(False)
            activate.assert_not_called()
            m._check(True)
            activate.assert_called_once_with(self.key)
            self.assertIn("error", m.rows["basalt-loop"])
        with patch.object(m, "start") as start:
            self.config.check_updates = False
            m.periodic()
            self.config.check_updates = True
            self.config.mock = True
            m.periodic()
            start.assert_not_called()

    def test_outdated_amd_update_falls_back_to_the_pinned_engine(self):
        pkg = strata.ENGINE_PACKAGES[(feeds.PLATFORM, "hip", "rdna2" if feeds.WIN else "rx6000")]
        key = strata.update_key(pkg)
        name = "0.1.85-0.1.85-" + "a" * 12
        update = store.directory(self.root, key) / name
        pinned = strata.engine_install_dir(self.root, pkg)
        control = self.root / "engine" / f"strata-control-{strata.CONTROL_VERSION}"

        def files(folder, *names):
            for item in names:
                (folder / item).parent.mkdir(parents=True, exist_ok=True)
                (folder / item).touch()

        for root in (update / "control", control):
            files(root, "serve/server.py", "strata_control/qwen4_family.py")
            files(strata.control_python(root).parent, strata.control_python(root).name)
        def engine(folder, version, exe):
            files(folder, exe)
            (folder / "engine-component.json").write_text(json.dumps({"version": version}), encoding="utf-8")

        engine(update / "shape", "0.1.85", strata.main_engine_exe_name())
        store.save(self.root, key, {"active": name, "previous": None})
        with patch.object(strata, "_sibling_strata_roots", return_value=[]):
            # Nothing usable is installed, so the next start downloads the pinned engine
            self.assertIsNone(strata.resolve_runtime(self.root, pkg)[1])
            engine(pinned, pkg["version"], strata.engine_exe_name())
            self.assertIsNone(strata.resolve_runtime(self.root, pkg)[1], "strata-q4-lite alone is not enough")
            engine(pinned, pkg["version"], strata.main_engine_exe_name())
            self.assertEqual(strata.resolve_runtime(self.root, pkg)[:2], (control, pinned))
            for version, expected in (("0.1.89", update / "shape"), ("0.1.100", update / "shape"), ("broken", pinned), (None, pinned)):
                with self.subTest(version):
                    engine(update / "shape", version, strata.main_engine_exe_name())
                    self.assertEqual(strata.resolve_runtime(self.root, pkg)[1], expected)

    def test_strata_selection_never_mixes_partial_components(self):
        pkg = strata.ENGINE_PACKAGES[(feeds.PLATFORM, "cuda", "cuda13")]
        key = strata.update_key(pkg)
        name = "0.1.80-0.1.79-123456abcdef"
        path = store.directory(self.root, key) / name
        store.save(self.root, key, {"active": name})
        for item in [strata.control_python(path / "control"), path / "control/serve/server.py",
                     path / "control/strata_control/qwen4_family.py", path / "shape" / strata.engine_exe_name()]:
            item.parent.mkdir(parents=True, exist_ok=True)
            item.touch()
        with patch.object(strata, "_sibling_strata_roots", return_value=[]):
            self.assertIsNone(strata.resolve_runtime(self.root, pkg)[0])
            (path / "shape/engine-component.json").touch()
            control, engine, comp, selected = strata.resolve_runtime(self.root, pkg)
            self.assertEqual((control, engine, comp), (path / "control", path / "shape", path))
            self.assertEqual(selected["version"], "0.1.79")
            self.assertIn("0.1.80", selected["label"])

    def test_single_worker_throttle_and_invalid_input(self):
        m = self.manager
        with patch.object(threading.Thread, "start") as start:
            self.assertTrue(m.start("check", automatic=True))
            self.assertFalse(m.start("check"))
            m.busy = False
            m.periodic()
            start.assert_called_once()
        with self.assertRaises(ValueError):
            m.start("install", "../../unsafe")

    def test_incomplete_managed_basalt_falls_back_and_loop_is_independent(self):
        for key, name in [("basalt", "0.8.1-123456abcdef"), ("basalt-loop", "0.8.0-loop10-abcdef123456")]:
            path = store.directory(self.root, key) / name
            store.save(self.root, key, {"active": name})
            for file in [basalt.binary(path), path / "serve/server.py", path / "vendor/numpy/__init__.py",
                         path / "python/python.exe"]:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
        stock = basalt.find_runtime(self.root)
        self.assertEqual(store.version(stock), "0.8.1")
        self.assertEqual(basalt.find_runtime(self.root, need_loop=True), path)
        self.assertTrue(basalt.is_loop2_v073_runtime(path))
        basalt.binary(stock).unlink()
        self.assertEqual(basalt.find_runtime(self.root), path)

    def test_runtime_store_update_preserves_corrupt_or_unreadable_selection_and_retries(self):
        sel = store.directory(self.root, self.key) / "selection.json"
        sel.parent.mkdir(parents=True, exist_ok=True)
        # Missing file starts cleanly from {}
        updated = store.update(self.root, self.key, lambda s: s.update(auto=True))
        self.assertEqual(updated, {"auto": True})

        # Corrupt JSON and non-dict JSON raise without overwriting the file
        for raw in ("{corrupt", "[1, 2, 3]", '"string"', "null"):
            with self.subTest(raw=raw):
                sel.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    store.update(self.root, self.key, lambda s: s.update(auto=False))
                self.assertEqual(sel.read_text(encoding="utf-8"), raw)

        # Transient PermissionError retries and succeeds without wiping state
        sel.write_text(json.dumps({"active": "b100-123456abcdef", "auto": True}), encoding="utf-8")
        real_read_text = type(sel).read_text
        calls = {"n": 0}

        def flaky_read(path_self, *args, **kwargs):
            if path_self == sel:
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise PermissionError("sharing violation")
            return real_read_text(path_self, *args, **kwargs)

        with patch.object(type(sel), "read_text", flaky_read), patch.object(store.time, "sleep"):
            res = store.update(self.root, self.key, lambda s: s.update(extra=1))
        self.assertEqual(calls["n"], 3)
        self.assertEqual(res["active"], "b100-123456abcdef")
        self.assertEqual(res["extra"], 1)

        # Persistent PermissionError raises and leaves file intact
        before_bytes = sel.read_bytes()
        def always_locked(path_self, *args, **kwargs):
            if path_self == sel:
                raise PermissionError("locked")
            return real_read_text(path_self, *args, **kwargs)

        with patch.object(type(sel), "read_text", always_locked), patch.object(store.time, "sleep"):
            with self.assertRaises(PermissionError):
                store.update(self.root, self.key, lambda s: s.update(extra=2))
        self.assertEqual(sel.read_bytes(), before_bytes)

    def test_managed_basalt_loop_not_shadowed_by_managed_upstream(self):
        def make_rt(key, name, *, flags_text=""):
            rt = store.directory(self.root, key) / name
            for file in (basalt.binary(rt), rt / "serve/server.py", rt / "vendor/numpy/__init__.py", rt / "python/python.exe"):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            if flags_text:
                (rt / "data").mkdir(parents=True, exist_ok=True)
                (rt / "data/flags.toml").write_text(flags_text, encoding="utf-8")
            store.save(self.root, key, {"active": name})
            return rt

        empty_sibs = {"qwen_prefixes": [], "llama_bin_roots": [], "model_dirs": []}
        with patch.object(basalt, "discover_sibling_assets", return_value=empty_sibs):
            upstream = make_rt("basalt", "0.12.0-111111111111")
            loop = make_rt("basalt-loop", "0.10.0-loop2-222222222222")
            for mid in basalt.GLM5_KEYS:
                self.assertEqual(basalt.find_runtime(self.root, model_id=mid), loop, mid)
            self.assertEqual(basalt.find_runtime(self.root, model_id="qwen4-basalt"), upstream)

            # Older managed upstream (0.8.0) must not hide managed basalt-loop (0.10.0-loop2) for Muse/Mistral 5
            old_upstream = make_rt("basalt", "0.8.0-333333333333",
                                   flags_text="[engine]\nkv.flag = { models = ['qwen4exp'] }\n")
            self.assertEqual(basalt.find_runtime(self.root, model_id="muse-glimmer-basalt"), loop)
            self.assertEqual(basalt.find_runtime(self.root, model_id="mistral5-nano-basalt"), loop)
            self.assertEqual(basalt.find_runtime(self.root, model_id="qwen4-basalt"), old_upstream)

    def test_preflight_rejects_broken_update_on_unmanaged_baseline(self):
        from ai_station import engine_preflight, supervisor

        key, new = "basalt", "0.12.0-" + "b" * 12
        unmanaged = self.root / "engine" / "basalt-0.11.0"
        managed_new = store.directory(self.root, key) / new
        for folder in (unmanaged, managed_new):
            (folder / "serve").mkdir(parents=True, exist_ok=True)
            (folder / "serve/service_load.py").write_text("def grammar_spec(): pass\n", encoding="utf-8")

        def plan_broken(config, model, backend, card, **_):
            if model != "qwen4-basalt":
                return {"ok": False, "error": "not installed"}
            sel = store.selected(self.root, key)
            if sel and sel.name == new:
                return {"ok": False, "error": "missing dll"}
            return {"ok": True, "engine": "basalt", "assets": {"engine_path": str(unmanaged)},
                    "cmd": ["python", "runner.py", "--host", "127.0.0.1"]}

        with patch.object(supervisor, "build_launch_spec", side_effect=plan_broken):
            reason = engine_preflight.check(self.config, {"mem_total": 32000, "mem_free": 100}, None, key, new)
        self.assertIn("missing dll", reason)

        # If the model stays ok on a different runtime (e.g. custom path / other channel), do not reject
        def plan_other_channel(config, model, backend, card, **_):
            if model != "qwen4-basalt":
                return {"ok": False, "error": "not installed"}
            return {"ok": True, "engine": "basalt", "assets": {"engine_path": str(unmanaged)},
                    "cmd": ["python", "runner.py", "--host", "127.0.0.1"]}

        with patch.object(supervisor, "build_launch_spec", side_effect=plan_other_channel):
            self.assertEqual(
                engine_preflight.check(self.config, {"mem_total": 32000, "mem_free": 100}, None, key, new), "",
            )

    def test_chained_updates_after_unmanaged_baseline_preserve_previous_none(self):
        old_name = "b150-" + "a" * 12
        new_name = "b200-" + "b" * 12
        for name in (old_name, new_name):
            folder = store.directory(self.root, self.key) / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / self.exe).write_bytes(b"bin")
        store.save(self.root, self.key, {"active": old_name, "previous": None})
        m = self.manager
        m.rows[self.key] = {"id": self.key}
        m.releases[self.key] = feeds.Release("b200", ())
        with patch.object(updates, "install", return_value=new_name), \
                patch.object(updates, "_installed", return_value="b150"), \
                patch.object(updates.engine_preflight, "check", return_value=""):
            m._activate(self.key)
        state = store.read(self.root, self.key)
        self.assertEqual(state["active"], new_name)
        self.assertIsNone(state["previous"])

        # Once old_name has answered a model, a subsequent update sets previous=old_name
        third_name = "b210-" + "c" * 12
        (store.directory(self.root, self.key) / third_name).mkdir(parents=True, exist_ok=True)
        store.save(self.root, self.key, {"active": new_name, "previous": None, "good": {"gemma4": new_name}})
        m.releases[self.key] = feeds.Release("b210", ())
        with patch.object(updates, "install", return_value=third_name), \
                patch.object(updates, "_installed", return_value="b200"), \
                patch.object(updates.engine_preflight, "check", return_value=""):
            m._activate(self.key)
        state2 = store.read(self.root, self.key)
        self.assertEqual((state2["active"], state2["previous"]), (third_name, new_name))

    def test_unpack_removes_outer_dir_retries_rename_and_chmods_linux_binaries(self):
        # 1. _unpack strips single top-level dir, deletes *-outer, and retries transient PermissionError
        archive = self.root / "pkg.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("nested/bin/basalt", b"elf")
            zf.writestr("nested/serve/server.py", b"# srv\n")
        dest = self.root / "stage" / "control"
        dest.parent.mkdir(parents=True, exist_ok=True)
        real_rename = type(dest).rename
        flaky = {"n": 0}

        def flaky_rename(path_self, target):
            flaky["n"] += 1
            if flaky["n"] == 1:
                raise PermissionError("defender lock")
            return real_rename(path_self, target)

        with patch.object(type(dest), "rename", flaky_rename), patch("ai_station.engines.runtime_download.time.sleep"):
            updates._unpack(archive, dest, lambda p: (p / "bin/basalt").is_file() and (p / "serve/server.py").is_file())
        self.assertTrue((dest / "bin/basalt").is_file())
        self.assertFalse(dest.with_name(dest.name + "-outer").exists())
        self.assertGreaterEqual(flaky["n"], 2)

        # 2. Linux install() chmods Basalt bin/* and Strata python3 + strata* binaries and leaves no *-outer dirs
        def zip_bytes(entries: dict[str, bytes]) -> bytes:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                for rel, data in entries.items():
                    zf.writestr(rel, data)
            return buf.getvalue()

        basalt_data = zip_bytes({"basalt-0.12.0/bin/basalt": b"elf", "basalt-0.12.0/serve/server.py": b"# s\n"})
        b_rel = feeds.Release("0.12.0", (feeds.Asset("https://example.org/b.zip", hashlib.sha256(basalt_data).hexdigest(), len(basalt_data)),))
        chmod_calls: list[tuple[str, int]] = []
        orig_chmod = type(dest).chmod

        def track_chmod(path_self, mode):
            chmod_calls.append((path_self.name, mode))
            return orig_chmod(path_self, mode)

        with patch.object(feeds, "WIN", False), \
                patch.object(basalt, "binary", side_effect=lambda r: r / "bin" / "basalt"), \
                patch.object(basalt, "find_py_env", return_value=self.root), \
                patch.object(type(dest), "chmod", track_chmod), \
                patch("urllib.request.urlopen", return_value=io.BytesIO(basalt_data)) as http:
            http.return_value.headers = {}
            b_name = updates.install(self.root, "basalt", b_rel, lambda *_: None, lambda: False)
        self.assertIn(("basalt", 0o755), chmod_calls)
        self.assertFalse((store.directory(self.root, "basalt") / b_name / "runtime-outer").exists())

        ctrl_data = zip_bytes({
            "ctrl-0.1.101/serve/server.py": b"# s\n",
            "ctrl-0.1.101/strata_control/qwen4_family.py": b"# q\n",
            "ctrl-0.1.101/python/bin/python3": b"elf",
        })
        shape_data = zip_bytes({
            "shape-0.1.101/strata": b"elf",
            "shape-0.1.101/strata-device": b"elf",
            "shape-0.1.101/engine-component.json": b'{"version":"0.1.101"}',
        })
        s_rel = feeds.Release("0.1.101-0.1.101", (
            feeds.Asset("https://example.org/ctrl.zip", hashlib.sha256(ctrl_data).hexdigest(), len(ctrl_data)),
            feeds.Asset("https://example.org/shape.zip", hashlib.sha256(shape_data).hexdigest(), len(shape_data)),
        ))
        chmod_calls.clear()
        payloads = [io.BytesIO(ctrl_data), io.BytesIO(shape_data)]
        for p in payloads:
            p.headers = {}
        with patch.object(feeds, "WIN", False), \
                patch.object(strata, "control_python", side_effect=lambda r: r / "python" / "bin" / "python3"), \
                patch.object(strata, "main_engine_exe_name", return_value="strata"), \
                patch.object(strata, "engine_exe_name", return_value="strata-q4-lite"), \
                patch.object(type(dest), "chmod", track_chmod), \
                patch("urllib.request.urlopen", side_effect=payloads):
            s_name = updates.install(self.root, "strata-hip-rx7900", s_rel, lambda *_: None, lambda: False)
        installed_strata = store.directory(self.root, "strata-hip-rx7900") / s_name
        self.assertEqual(sorted(p.name for p in installed_strata.iterdir()), ["control", "shape"])
        self.assertIn(("python3", 0o755), chmod_calls)
        self.assertIn(("strata", 0o755), chmod_calls)
        self.assertIn(("strata-device", 0o755), chmod_calls)
