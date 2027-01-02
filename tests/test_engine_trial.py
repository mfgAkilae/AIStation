"""Start real processes to prove the trial of a new engine, the way back and the deletion of old versions."""

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_station import engine_preflight, engine_releases as feeds, engine_trial, engine_updates as updates, supervisor
from ai_station.config import Config
from ai_station.engines import runtime_store as store
from tests.isolation import isolate

KEY = "llama-vulkan"
OLD, NEW = "b100-" + "a" * 12, "b200-" + "b" * 12
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
FAKE = Path(__file__).with_name("fake_engine.py")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Case(unittest.TestCase):
    def setUp(self):
        isolate(self)
        self.root = Path(os.environ["LOCALAPPDATA"]) / "storage"
        self.config = Config(storage_dir=str(self.root), api_port=free_port(), api_host="127.0.0.1", scan_dirs=[],
                             register_clients=False, agents=[], check_updates=False)

    def folder(self, name, key=KEY):
        return store.directory(self.root, key) / name

    def install(self, name, key=KEY):
        self.folder(name, key).mkdir(parents=True)
        (self.folder(name, key) / EXE).write_bytes(b"engine")
        an_hour_ago = time.time() - 2 * store.STAGING_AGE
        os.utime(self.folder(name, key), (an_hour_ago, an_hour_ago))
        return self.folder(name, key)

    def state(self, key=KEY):
        return store.read(self.root, key)


class TrialTests(Case):
    def setUp(self):
        super().setUp()
        self.starts = self.root / "starts.txt"
        self.modes = {}
        self.weights = self.root / "model.gguf"
        for name in (OLD, NEW):
            self.install(name)
        self.weights.write_bytes(b"w")
        store.save(self.root, KEY, {"active": NEW, "previous": OLD})
        self.supervisor = supervisor.Supervisor(self.config)
        self.addCleanup(self.supervisor.stop)

    def plan(self, family="gemma4"):
        with store.for_family(family):
            exe = store.llama_server(self.root, "vulkan")
        if exe is None:
            return {"ok": False, "error": "nothing installed"}
        name = exe.parent.name
        return {
            "ok": True, "model_id": "m", "api_model_id": "fake", "engine": "llama_gemma", "family": family,
            "engine_label": "llama.cpp " + store.version(exe.parent),
            "plan": {"ok": True, "context": 8192, "needed_gib": 1.0, "engine": name},
            "assets": {"engine_path": str(exe), "target_path": str(self.weights)},
            "cmd": [sys.executable, str(FAKE), str(self.config.api_port), self.modes.get(name, "ok"), str(self.starts)],
            "env": dict(os.environ),
        }

    def start(self, wait=True, family="gemma4", **modes):
        self.modes = {OLD: modes.get("old", "ok"), NEW: modes.get("new", "ok")}
        launch = dict(self.plan(family), plan_again=lambda: self.plan(family))
        ok, message = self.supervisor.start("m", "vulkan", {"index": 0, "name": "GPU"}, prepared_launch=launch,
                                            skip_port_probe=True)
        self.assertTrue(ok, message)
        deadline = time.monotonic() + 60
        while wait and self.supervisor.state == "starting" and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.supervisor.state

    def started(self):
        return self.starts.read_text(encoding="utf-8").split()

    def test_an_answer_ends_the_trial_and_later_starts_are_not_tested(self):
        self.assertEqual(self.start(), "running")
        self.assertEqual(self.state()["good"], {"gemma4": NEW})
        self.assertEqual(self.supervisor.notice, "")
        with patch.object(engine_trial, "probe") as probe:
            self.assertEqual(self.start(), "running")
            probe.assert_not_called()

    def test_a_failing_version_is_replaced_once_and_only_for_this_family(self):
        for mode in ("crash", "die", "broken"):
            with self.subTest(mode):
                store.save(self.root, KEY, {"active": NEW, "previous": OLD})
                self.starts.unlink(missing_ok=True)
                self.assertEqual(self.start(new=mode), "running")
                self.assertEqual(self.started(), [mode, "ok"])
                self.assertEqual(self.state()["bad"], {"gemma4": [NEW]})
                self.assertEqual(self.state()["good"], {"gemma4": OLD})
                self.assertEqual(self.supervisor.engine_label, "llama.cpp b100")
                self.assertEqual(self.supervisor.launch["plan"]["engine"], OLD)
                self.assertIn("b200", self.supervisor.notice)
                self.assertEqual(self.start(new=mode), "running")
                self.assertEqual(self.started(), [mode, "ok", "ok"], "the next start goes straight to the old one")
                self.assertEqual(store.held_back(self.root, KEY), ["gemma4"])
                with store.for_family("muse"):
                    self.assertEqual(store.selected(self.root, KEY).name, NEW)

    def test_a_version_that_hangs_is_replaced(self):
        with patch.object(engine_trial, "PROBE_TIMEOUT", 1.0):
            self.assertEqual(self.start(new="slow"), "running")
        self.assertEqual(self.started(), ["slow", "ok"])
        self.assertEqual(self.state()["bad"], {"gemma4": [NEW]})

    def test_nothing_is_blamed_when_the_old_version_fails_too(self):
        self.assertEqual(self.start(new="crash", old="crash"), "error")
        self.assertEqual(self.started(), ["crash", "crash"])
        self.assertIn("--made-up", self.supervisor.error)
        self.assertIn("llama.cpp b100 did not start either", self.supervisor.error)
        self.assertNotIn("bad", self.state())

    def test_shortage_missing_weights_and_proven_versions_do_not_switch(self):
        self.assertEqual(self.start(new="oom"), "error")
        self.assertIn("VRAM", self.supervisor.hint)
        self.weights.unlink()
        self.assertEqual(self.start(new="crash"), "error")
        self.weights.write_bytes(b"w")
        store.mark_good(self.root, KEY, NEW, "gemma4")
        self.assertEqual(self.start(new="crash"), "error")
        self.assertEqual(self.started(), ["oom", "crash", "crash"])
        self.assertNotIn("bad", {k: v for k, v in self.state().items() if v})

    def test_an_empty_answer_and_a_lone_engine_keep_running_without_a_verdict(self):
        self.assertEqual(self.start(new="empty"), "running")
        self.assertNotIn("good", self.state())
        store.save(self.root, KEY, {"active": NEW, "previous": None})
        self.assertEqual(self.start(new="broken"), "running", "there is no other version to use")
        self.assertEqual(self.supervisor.engine_label, "llama.cpp b200")
        self.assertNotIn("bad", self.state())

    def test_stop_during_the_test_answer_decides_nothing(self):
        self.start(wait=False, new="slow")
        deadline = time.monotonic() + 30
        while not any("listening" in line for line in self.supervisor.log) and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        self.assertEqual(self.supervisor.state, "starting")
        self.assertTrue(self.supervisor.stop()[0])
        time.sleep(0.5)
        self.assertEqual(self.supervisor.state, "stopped")
        self.assertEqual(self.started(), ["slow"])
        self.assertEqual(self.state(), {"active": NEW, "previous": OLD})

    def test_an_answer_from_another_process_on_the_port_proves_nothing(self):
        other = subprocess.Popen([sys.executable, str(FAKE), str(self.config.api_port), "ok", str(self.starts)],
                                 stdout=subprocess.DEVNULL)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        deadline = time.monotonic() + 30
        while engine_trial.port_free("127.0.0.1", self.config.api_port) and time.monotonic() < deadline:
            time.sleep(0.05)
        real = engine_trial.port_free
        with patch.object(engine_trial, "port_free", side_effect=lambda host, port, timeout=0: real(host, port)):
            self.start(new="empty")
        self.assertEqual(self.state(), {"active": NEW, "previous": OLD})


class StoreTests(Case):
    def test_family_selection_prefers_the_last_answer_over_the_previous_version(self):
        older = "b50-" + "c" * 12
        for name in (OLD, NEW, older):
            self.install(name)
        store.save(self.root, KEY, {"active": NEW, "previous": OLD, "good": {"muse": older}, "bad": {"muse": [NEW]}})
        self.assertEqual(store.selected(self.root, KEY).name, NEW)
        with store.for_family("muse"):
            self.assertEqual(store.selected(self.root, KEY).name, older)
            with store.trying(KEY, OLD):
                self.assertEqual(store.selected(self.root, KEY).name, OLD)
        with store.for_family("glm5"), store.without(KEY, NEW):
            self.assertEqual(store.selected(self.root, KEY).name, OLD)
        store.mark_good(self.root, KEY, NEW, "muse")
        self.assertEqual(store.held_back(self.root, KEY), [])

    def test_every_llama_channel_can_be_selected(self):
        for backend in ("cuda", "vulkan", "rocm", "nvfp4"):
            with self.subTest(backend):
                self.install(NEW, "llama-" + backend)
                store.save(self.root, "llama-" + backend, {"active": NEW})
                self.assertEqual(store.llama_server(self.root, backend), self.folder(NEW, "llama-" + backend) / EXE)

    def test_parallel_writers_keep_each_others_results(self):
        store.save(self.root, KEY, {"active": NEW, "auto": True})
        threads = [threading.Thread(target=store.mark_good, args=(self.root, KEY, NEW, f"f{i}")) for i in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(self.state()["good"]), 20)
        self.assertTrue(self.state()["auto"])

    def test_surplus_needs_an_answer_and_spares_everything_that_is_referred_to(self):
        names = [f"b{n}-" + "d" * 12 for n in range(5)]
        for name in names:
            self.install(name)
        self.install("own-files")
        staged = "b9-" + "f" * 12
        self.install(staged)
        os.utime(self.folder(staged))
        fresh, stale = self.install("tmpabcdefgh"), self.install("tmp_1g02_ij")
        os.utime(stale, (1, 1))
        active, previous, fallback, custom, unused = names

        def surplus():
            return [p.name for p in store.surplus(self.root, KEY, (self.folder(custom) / EXE,))]

        self.assertEqual(surplus(), [stale.name], "no state")
        (self.folder("selection.json")).write_text("{broken", encoding="utf-8")
        self.assertEqual(surplus(), [stale.name], "damaged state")
        state = {"active": active, "previous": previous, "good": {"muse": fallback}}
        store.save(self.root, KEY, state)
        self.assertEqual(surplus(), [stale.name], "the active version has not answered yet")
        state["good"]["qwen4"] = active
        store.save(self.root, KEY, state)
        self.assertEqual(surplus(), [stale.name, unused])
        self.assertEqual(store.clean(self.root, KEY, [*names, staged, "own-files", "..", fresh.name, stale.name],
                                     (self.folder(custom) / EXE,)), 2)
        left = {p.name for p in store.directory(self.root, KEY).iterdir() if p.is_dir()}
        self.assertEqual(left, {active, previous, fallback, custom, staged, "own-files", fresh.name})

    def test_a_running_version_and_a_link_are_never_deleted(self):
        folder = self.install(OLD)
        self.install(NEW)
        store.save(self.root, KEY, {"active": NEW, "previous": None, "good": {"muse": NEW}})
        shutil.copy2(shutil.which("ping" if os.name == "nt" else "sh"), folder / EXE)
        os.utime(folder, (1, 1))
        process = subprocess.Popen([str(folder / EXE), *(["-n", "60", "127.0.0.1"] if os.name == "nt" else ["-c", "read line"])],
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        self.addCleanup(process.stdin.close)
        try:
            self.assertIsNone(process.poll())
            self.assertEqual(store.clean(self.root, KEY, [OLD]), 0)
            self.assertTrue((folder / EXE).is_file())
        finally:
            process.kill()
            process.wait()
        deadline = time.monotonic() + 10
        while not store.clean(self.root, KEY, [OLD]) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(folder.exists())

        target = self.root / "elsewhere"
        target.mkdir()
        (target / "precious.txt").write_text("x", encoding="utf-8")
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(folder), str(target)], check=True, capture_output=True)
        else:
            folder.symlink_to(target)
        self.assertEqual(store.surplus(self.root, KEY), [])
        self.assertFalse(store.discard(self.root, KEY, OLD))
        self.assertTrue((target / "precious.txt").is_file())


class ManagerTests(Case):
    def setUp(self):
        super().setUp()
        self.manager = updates.EngineUpdates(self.config, lambda: {"name": "GPU"}, lambda: None)
        self.manager.rows[KEY] = {"id": KEY, "label": "llama.cpp"}
        self.manager.releases[KEY] = feeds.Release("b200", ())

    def activate(self, reason="", name=NEW):
        def install(*_):
            self.install(name)
            return name
        with patch.object(updates, "install", side_effect=install), \
                patch.object(updates, "_installed", return_value="b100"), \
                patch.object(engine_preflight, "check", return_value=reason):
            self.manager._activate(KEY)

    def test_a_rejected_release_is_deleted_and_not_installed_again_by_itself(self):
        self.install(OLD)
        store.save(self.root, KEY, {"active": OLD, "previous": None, "good": {"muse": OLD}, "auto": True})
        with self.assertRaisesRegex(ValueError, "needs --foo"):
            self.activate("Gemma needs --foo, which it no longer has.")
        self.assertFalse(self.folder(NEW).exists())
        self.assertEqual(self.state()["active"], OLD)
        self.assertIn("needs --foo", self.manager.rows[KEY]["error"])
        self.assertTrue(self.manager._rejected(self.state(), "b200"))
        self.assertFalse(self.manager._rejected(self.state(), "b201"))
        with patch.object(updates, "__version__", "99.0.0"):
            self.assertFalse(self.manager._rejected(self.state(), "b200"), "a newer app may support it")
        self.activate()
        self.assertEqual((self.state()["active"], self.state()["previous"]), (NEW, OLD))
        self.assertNotIn("rejected", self.state())
        self.assertNotIn("error", self.manager.rows[KEY])

    def test_roll_back_skips_a_version_that_never_answered(self):
        untested = "b150-" + "e" * 12
        self.install(OLD), self.install(untested)
        store.save(self.root, KEY, {"active": untested, "previous": OLD, "good": {"muse": OLD}})
        self.activate()
        self.assertEqual((self.state()["active"], self.state()["previous"]), (NEW, OLD))

    def test_old_versions_are_only_deleted_after_the_dialog(self):
        for name in (OLD, NEW, "b50-" + "c" * 12):
            self.install(name)
        store.save(self.root, KEY, {"active": NEW, "previous": OLD})
        store.mark_good(self.root, KEY, NEW, "muse")
        self.manager._scan()
        with patch.object(self.manager, "ASK_BYTES", 1):
            cleanup = self.manager.snapshot()["cleanup"]
            self.assertTrue(cleanup["ask"])
            self.assertEqual(cleanup["engines"][0]["versions"], 1)
            self.assertTrue(self.folder("b50-" + "c" * 12).exists())
            listed = {row["id"]: row["names"] for row in cleanup["engines"]}
            self.manager._run("keep", "", False, None, listed)
            self.assertFalse(self.manager.snapshot()["cleanup"]["ask"])
            self.assertEqual(len(self.manager.snapshot()["cleanup"]["engines"]), 1)
        self.manager._run("clean", "", False, None, {KEY: [OLD, NEW]})
        self.assertTrue(self.folder("b50-" + "c" * 12).exists(), "the dialog did not list it")
        with self.assertRaises(ValueError):
            self.manager.start("clean")
        self.manager._run("clean", "", False, None, listed)
        self.assertIn("Freed", self.manager.message)
        self.assertFalse(self.folder("b50-" + "c" * 12).exists())
        self.assertEqual(self.manager.snapshot()["cleanup"]["engines"], [])
        self.assertTrue(self.folder(OLD).exists() and self.folder(NEW).exists())

    def test_held_families_are_listed_and_can_try_again(self):
        self.install(OLD), self.install(NEW)
        store.save(self.root, KEY, {"active": NEW, "previous": OLD, "good": {"muse": OLD}, "bad": {"muse": [NEW]}})
        with patch.object(updates, "_installed", return_value="b200"):
            self.manager._refresh(KEY)
            self.assertEqual([h["version"] for h in self.manager.rows[KEY]["held"]], ["b100"])
            self.manager._run("retry", KEY, False, None)
        self.assertEqual(self.manager.rows[KEY]["held"], [])
        with store.for_family("muse"):
            self.assertEqual(store.selected(self.root, KEY).name, NEW)


class PreflightTests(Case):
    def check(self, new_flags="context,host,ple-io", new_source="def grammar_spec(): pass", usable=True):
        key, now, new = "basalt", "0.10.0-" + "a" * 12, "0.11.0-" + "b" * 12
        for name, flags, source in ((now, "context,host,ple-io", "def grammar_spec(): pass"), (new, new_flags, new_source)):
            folder = self.folder(name, key)
            for sub in ("data", "serve", "python"):
                (folder / sub).mkdir(parents=True)
            (folder / "python/lib.py").write_text("grammar_spec", encoding="utf-8")
            (folder / "serve/service_load.py").write_text(source, encoding="utf-8")
            (folder / "data/flags.toml").write_text(
                "[engine]\n" + "".join(f'{f}.flag = "--{f}"\n{f}.help = "x"\n' for f in flags.split(",")), encoding="utf-8")
        store.save(self.root, key, {"active": now})

        def plan(config, model, backend, card, **_):
            self.assertEqual(card["mem_free"], 32000)
            if model != "qwen4-basalt":
                return {"ok": False, "needs_setup": True, "error": "not installed"}
            root = store.selected(self.root, key)
            if root.name == new and not usable:
                return {"ok": False, "needs_setup": True, "error": "Model/engine files missing"}
            return {"ok": True, "engine": "basalt", "family": "qwen4", "assets": {"engine_path": str(root)},
                    "cmd": ["python", "runner.py", "--context", "8192", "--host=127.0.0.1", "--known-to-nobody"]}

        with patch.object(supervisor, "build_launch_spec", side_effect=plan):
            return engine_preflight.check(self.config, {"mem_total": 32000, "mem_free": 100}, None, key, new)

    def test_a_compatible_version_passes(self):
        self.assertEqual(self.check(new_flags="context,host,ple-io,gpu-mode"), "")

    def test_missing_arguments_hooks_and_programs_are_named(self):
        self.assertIn("--host", self.check(new_flags="context,ple-io"))

    def test_an_argument_added_by_the_runner_counts(self):
        self.assertIn("--ple-io", self.check(new_flags="context,host"))

    def test_a_missing_hook_is_named_even_if_the_bundled_python_contains_the_word(self):
        self.assertIn("grammar_spec", self.check(new_source="pass"))

    def test_an_engine_that_cannot_run_an_installed_model_is_rejected(self):
        self.assertIn("files missing", self.check(usable=False))


if __name__ == "__main__":
    unittest.main()
