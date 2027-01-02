"""The real dashboard in a headless browser against a simulated station."""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.request
from unittest import mock

from ai_station import app
from ai_station.config import Config
from ai_station.engines import runtime_store
from tests.browser import Page, find_browser
from tests.isolation import isolated_env
from tests.test_converters import _write_gguf

VISIBLE_VIEWS = "[...document.querySelectorAll('.nav-tab')].map(t => t.id.replace('tab', 'view'))" \
                ".filter(id => document.getElementById(id).offsetParent !== null)"


@unittest.skipUnless(find_browser(), "Chrome or Edge required to exercise the dashboard")
class DashboardBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        env = isolated_env()
        root = env.__enter__()
        cls.addClassCleanup(env.__exit__, None, None, None)
        source = root / "Browser test Q6_K.gguf"
        _write_gguf(source, {"general.architecture": "muse-glimmer", "general.name": "Browser test"}, [])
        cls.station = app.Station(Config(mock=True, station_port=0, open_window=False, scan_dirs=[],
                                         config_path=str(root / "ai-station.json"), custom_models=[str(source)]))
        cls.addClassCleanup(cls.station.shutdown)
        cls.station.start_background(auto_start_model=False)
        server = app.make_http_server(cls.station)
        cls.addClassCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        cls.url = f"http://127.0.0.1:{server.server_port}/"

    def setUp(self) -> None:
        self.page = Page(self.url)
        self.addCleanup(self.page.close)
        self.page.wait("document.querySelectorAll('.m-row').length > 20")

    def tearDown(self) -> None:
        self.page.run("1")  # Collects errors that are still on their way.
        self.assertEqual(self.page.errors, [])

    def click(self, element_id: str) -> None:
        self.page.run(f"document.getElementById('{element_id}').click()")

    def poll(self) -> None:
        self.page.run("window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}))")

    def test_install_buttons_disabled_during_update_check(self) -> None:
        update = {"status": "available", "available": {"version": "99.0.0"}, "can_self_update": True}
        buttons = "[btnInstallUpdate, btnSettingsInstallUpdate]"
        with mock.patch.object(self.station.updates, "snapshot", return_value=update):
            self.poll()
            self.page.wait("updateBanner.classList.contains('show')")
            self.assertTrue(self.page.run(buttons + ".every(b => !b.disabled && !b.classList.contains('hidden'))"))
            for status, marker in (("checking", "btnCheckUpdates.disabled"),
                                   ("downloading", "!updateProgressTrack.classList.contains('hidden')"),
                                   ("available", "!btnCheckUpdates.disabled")):
                with self.subTest(status=status):
                    update["status"] = status
                    self.poll()
                    self.page.wait(marker)
                    self.assertEqual(self.page.run(buttons + ".map(b => b.disabled)"), [status != "available"] * 2)
                    self.assertEqual(self.page.run("settingsUpdateProgressTrack.classList.contains('hidden')"),
                                     status != "downloading")
            # Disable immediately, even before the POST has reached the updater.
            self.page.run("""const original = fetch;
                window.fetch = (url, opts) => url === '/api/update/check' ? new Promise(() => {}) : original(url, opts);
                btnCheckUpdates.click()""")
            self.assertTrue(self.page.run(buttons + ".every(b => b.disabled)"))

    def test_parked_selection_is_not_the_running_telemetry_worker(self) -> None:
        self.click("tabStudio")
        selected, other = self.page.run(
            "[...document.querySelectorAll('.m-row:not(.too-large)')].slice(0, 2).map(b => b.dataset.mid)")
        self.page.run(f"""document.querySelector('.m-row[data-mid="{selected}"]').click()""")
        snapshot = self.station.state_payload()
        snapshot.update(active_model_id=selected, telemetry_model_id="worker-a",
                        server={"state": "running", "model_id": other},
                        recommendation={"model_id": selected, "model_short": "B"},
                        qwen4_profiles=[{"id": "test", "model_id": selected, "active": True, "ok": True, "ready": True}],
                        residency={"enabled": True, "loaded": [{"id": "worker-a", "model": other, "state": "running"}],
                                   "parked": [{"id": "worker-b", "model": selected, "state": "parked"}]})
        profile = """document.querySelector('[data-q4-apply="test"]')"""
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.page.wait("!!" + profile)
            self.assertEqual(self.page.run("document.querySelector('.m-row.selected .m-status').textContent"), "In RAM")
            self.assertEqual(self.page.run("document.querySelector('.m-row .is-running').closest('button').dataset.mid"), other)
            self.assertEqual(self.page.run("btnLoadSelected.textContent.trim()"), "Load from RAM")
            self.assertTrue(self.page.run("detailPane.textContent.includes('Parked in RAM')"))
            self.assertIsNone(self.page.run("document.getElementById('btnParkSelected')"))
            self.assertNotEqual(self.page.run("btnLoadIdeal.textContent"), "View telemetry")
            self.assertEqual(self.page.run(profile + ".textContent"), "Load")
            # Intercept all load actions before they can reach even the simulated station.
            self.page.run("""const original = fetch, actions = [];
                window.fetch = (url, opts) => {
                    if (!['/api/switch', '/api/preset'].includes(url)) return original(url, opts);
                    actions.push([url, JSON.parse(opts.body)]);
                    return new Promise(() => {});
                };
                btnLoadSelected.click(); btnLoadIdeal.click(); document.querySelector('[data-q4-apply="test"]').click()""")
            self.assertEqual(self.page.run("actions.map(([url, body]) => [url, body.model || body.preset])"),
                             [["/api/switch", selected], ["/api/switch", selected], ["/api/preset", "test"]])
            # Keep server.state unchanged. Residency alone must refresh the cached profile controls.
            snapshot["residency"] = {"loaded": [{"id": "worker-b", "model": selected, "state": "running"}]}
            self.poll()
            self.page.wait(profile + ".textContent === 'Telemetry'")
            self.assertEqual(self.page.run("btnLoadIdeal.textContent"), "View telemetry")
            self.assertEqual(self.page.run("btnLoadSelected.textContent.trim()"), "View telemetry")
            snapshot["residency"] = {}
            self.poll()
            self.page.wait(profile + ".textContent === 'Load'")
            self.assertEqual(self.page.run("document.querySelector('.m-row .is-running').closest('button').dataset.mid"), other)

    def test_page_loads_its_files_and_every_tab_shows_one_view(self) -> None:
        for path, kind in (("", "text/html"), ("dashboard.css", "text/css"), ("dashboard.js", "text/javascript")):
            with self.subTest(path=path), urllib.request.urlopen(self.url + path, timeout=10) as response:
                self.assertEqual(response.headers.get_content_type(), kind)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertNotIn("Checking hardware", self.page.run("document.getElementById('statusModel').textContent"))
        self.assertEqual(self.page.run(VISIBLE_VIEWS), ["viewHome"])
        for tab in ("Studio", "Telemetry", "Routing", "Bench", "Home"):
            with self.subTest(tab=tab):
                self.click("tab" + tab)
                self.assertEqual(self.page.run(VISIBLE_VIEWS), ["view" + tab])
                self.assertEqual(self.page.run(f"document.getElementById('tab{tab}').ariaSelected"), "true")

    def test_model_search_filters_the_list(self) -> None:
        self.click("tabStudio")
        titles = "[...document.querySelectorAll('.m-row')].map(r => r.textContent.toLowerCase())"
        everything = len(self.page.run(titles))
        search = "(() => {{ const i = document.getElementById('searchInput'); i.value = '{}';" \
                 " i.dispatchEvent(new Event('input')); }})()"
        self.page.run(search.format("gemma"))
        found = self.page.run(titles)
        self.assertTrue(found)
        self.assertLess(len(found), everything)
        self.assertTrue(all("gemma" in title for title in found), found)
        self.page.run(search.format("no such model"))
        self.assertEqual(self.page.run(titles), [])
        self.page.run(search.format(""))
        self.assertEqual(len(self.page.run(titles)), everything)

    def test_converter_previews_before_starting_the_selected_engine(self) -> None:
        self.click("tabStudio")
        self.page.run("""document.querySelector('.m-row[data-mid^="local:browser-test"]').click()""")
        with mock.patch("ai_station.conversion.betta.validate_source"), \
                mock.patch("ai_station.conversion._free_gb", return_value=500), \
                mock.patch.object(self.station.setup, "start", return_value=(True, "Started")) as start:
            self.click("btnConvert")
            self.page.wait("document.querySelectorAll('#convertOptions button').length === 2")
            start.assert_not_called()
            dialog = self.page.run("document.getElementById('convertDialog').textContent")
            for label in ("Browser test Q6_K.gguf", "GB download", "extra disk", "Convert to Basalt", "Prepare for Strata"):
                self.assertIn(label, dialog)
            self.page.run("document.querySelector('#convertOptions button').click()")
            self.page.wait("!document.getElementById('convertDialog').open")
            start.assert_called_once()
            self.assertTrue(start.call_args.args[0].startswith("basalt-muse-"))
            self.assertGreater(start.call_args.kwargs["conversion_gb"], 19)

    def test_quick_switcher_opens_with_the_keyboard_and_filters(self) -> None:
        self.page.run("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'k', ctrlKey: true, bubbles: true}))")
        self.assertTrue(self.page.run("document.getElementById('cmdDialog').open"))
        self.page.run("(() => { const i = document.getElementById('cmdInput'); i.value = 'theme'; i.oninput(); })()")
        self.assertIn("theme", self.page.run("document.querySelector('.cmd-item').textContent").lower())
        before = self.page.run("document.documentElement.dataset.theme || ''")
        self.page.run("document.querySelector('.cmd-item').click()")
        self.assertNotEqual(self.page.run("document.documentElement.dataset.theme || ''"), before)

    def test_command_selection_exposes_active_option(self) -> None:
        self.click("statusPill")
        self.page.run("cmdInput.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true}))")
        self.assertEqual(self.page.run("cmdInput.getAttribute('aria-activedescendant')"), "cmdOption1")
        self.assertEqual(self.page.run("cmdOption1.getAttribute('aria-selected')"), "true")
        self.page.run("cmdInput.value = 'no matching command'; cmdInput.oninput()")
        self.assertIsNone(self.page.run("cmdInput.getAttribute('aria-activedescendant')"))

    def test_copy_and_settings_failures_are_visible(self) -> None:
        self.click("btnSettings")
        self.page.run("""Object.defineProperty(navigator, 'clipboard', {value: {writeText: () => Promise.reject(new Error('denied'))}, configurable: true});
            lanUrlPreview.value = "http://example.test"; btnCopyLanUrl.click()""")
        self.page.wait("settingsError.textContent.includes('Clipboard unavailable')")
        self.page.run("""const original = fetch; window.fetch = (url, opts) => url === '/api/settings' && opts?.method === 'POST'
            ? Promise.resolve(new Response(JSON.stringify({error: 'Bad setting'}), {status: 400})) : original(url, opts);
            btnSaveOnly.click()""")
        self.page.wait("settingsError.textContent.includes('Invalid setting')")
        self.assertTrue(self.page.run("settingsModal.open"))

    def test_benchmark_retries_after_transient_failure(self) -> None:
        self.page.run("""const original = fetch; window.benchRequests = 0;
            window.fetch = (url, opts) => {
                if (url === '/api/benchmark' && ++benchRequests === 1)
                    return Promise.resolve(new Response(JSON.stringify({error: 'temporary'}), {status: 503}));
                return original(url, opts);
            }; tabBench.click()""")
        self.page.wait("benchRequests >= 2")

    def test_residency_counts_keep_detail_focus_and_pool_load_uses_pool(self) -> None:
        self.click("tabStudio")
        selected = self.page.run("document.querySelector('.m-row.selected').dataset.mid")
        snapshot = self.station.state_payload()
        snapshot.update(active_model_id=selected, server={"state": "running", "model_id": selected},
                        residency={"enabled": True, "loaded": [{"id": "worker", "model": selected,
                                   "state": "running", "active": 0}],
                                   "parked": [{"id": "parked-worker", "model": selected, "state": "parked"}]})
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.page.wait("!!document.getElementById('btnParkSelected')")
            self.page.run("detailPane.querySelector('details').open = true; detailPane.querySelector('summary').focus()")
            snapshot["residency"]["loaded"][0]["active"] = 1
            self.poll()
            self.page.wait("btnParkSelected.disabled")
            self.assertTrue(self.page.run("detailPane.querySelector('details').open && document.activeElement === detailPane.querySelector('summary')"))
            self.click("tabHome")
            self.page.wait("!!document.querySelector('[data-mem-action=load]')")
            self.page.run("""const original = fetch; window.poolRequest = null;
                window.fetch = (url, opts) => {
                    if (url === '/api/pool') { poolRequest = JSON.parse(opts.body); return new Promise(() => {}); }
                    return original(url, opts);
                }; document.querySelector('[data-mem-action="load"]').click()""")
            self.assertEqual(self.page.run("poolRequest"), {"action": "load", "name": "parked-worker"})

    def test_settings_are_saved_to_the_station(self) -> None:
        self.click("btnSettings")
        self.assertTrue(self.page.run("document.getElementById('settingsModal').open"))
        self.page.run("document.getElementById('s_idle_unload_minutes').value = 37")
        self.click("btnSaveOnly")
        self.page.wait("!document.getElementById('settingsModal').open")
        self.assertEqual(self.station.config.idle_unload_minutes, 37)

    def test_glimmer_drafting_mirrors_the_per_model_strata_setting(self) -> None:
        self.click("btnSettings")
        self.assertTrue(self.page.run("document.getElementById('settingsModal').open"))
        self.assertIn("q4_1", self.page.run("Array.from(document.getElementById('s_glimmer_kv').options, o => o.value)"))
        for field, mode, mirror, expected in (
            ("glimmer", "dflash2", "strata", "dflash2"),
            ("strata", "mtp", "glimmer", "auto"),
            ("glimmer", "off", "strata", "off"),
        ):
            self.page.run(f"(() => {{ const s = document.getElementById('s_{field}_drafting');"
                          f" s.value = '{mode}'; s.dispatchEvent(new Event('change')); }})()")
            self.assertEqual(self.page.run(f"document.getElementById('s_{mirror}_drafting').value"), expected)
        self.page.run("document.getElementById('settingsModal').close()")

    def test_delayed_autotune_cannot_overwrite_manual_edits_or_another_dialog(self) -> None:
        self.page.run("""const original = fetch;
            let delayNext = false, reply;
            window.fetch = (url, opts) => {
                if (url !== '/api/autotune') return original(url, opts);
                const {mode} = JSON.parse(opts.body);
                const data = {reasons: [mode], patch: {autotune_mode: mode, context_size: 32768, slots: 1}};
                const response = {ok: true, json: async () => data};
                if (!delayNext) return Promise.resolve(response);
                delayNext = false;
                return new Promise(resolve => { reply = () => resolve(response); });
            };
            const speed = () => { delayNext = true; document.querySelector('[data-at=max_speed]').click(); };
            const edit = () => { s_context_size.value = 98304; s_context_size.dispatchEvent(new Event('input')); };
            const form = () => [s_autotune_mode.value, s_context_size.value, s_slots.value, autotuneReasons.textContent];
            btnSettings.click()""")
        # A current reply should still apply. Use a fresh request for each kind of invalidation.
        self.page.run("speed(); reply()")
        self.page.wait("autotuneReasons.textContent === 'max_speed'")
        self.assertEqual(self.page.run("form()"), ["max_speed", "32768", "1", "max_speed"])
        for edit in ("document.querySelector('[data-at=custom]').click(); edit()", "edit()",
                     """document.querySelector('[data-ctx="65536"]').click()""",
                     """document.querySelector('[data-slot="4"]').click()""",
                     "btnCancelSettings.click(); btnSettings.click()",
                     """btnCancelSettings.click(); document.querySelector('.m-row:not(.selected)').click();
                        btnTuneSelected.click()"""):
            with self.subTest(edit=edit):
                self.page.run("speed(); " + edit)
                expected = self.page.run("form()")
                self.page.run("reply()")
                self.assertEqual(self.page.run("form()"), expected)

    def test_update_channel_can_be_switched(self) -> None:
        config = self.station.config
        self.addCleanup(setattr, config, "update_channel", config.update_channel)
        self.addCleanup(setattr, config, "idle_unload_minutes", config.idle_unload_minutes)
        self.addCleanup(setattr, config, "context_size", config.context_size)
        self.addCleanup(setattr, config, "model_settings", config.model_settings.copy())
        # Block state refreshes so an immediate reopen always races the post-save poll.
        self.page.run("""const original = fetch;
            window.fetch = (url, opts) => url.startsWith('/api/state') ? new Promise(() => {}) : original(url, opts);
            btnSettings.click()""")
        initial = self.page.run("s_update_channel.value")
        for channel in ("beta" if initial == "stable" else "stable", initial):
            with self.subTest(channel):
                self.page.run("(() => { const s = document.getElementById('s_update_channel');"
                              f" s.value = '{channel}'; s.dispatchEvent(new Event('change')); }})()")
                self.assertTrue(self.page.run("document.getElementById('updateChannelHelp').textContent"))
                self.click("btnSaveOnly")
                self.page.wait("!document.getElementById('settingsModal').open")
                self.assertEqual(self.station.config.update_channel, channel)
                self.assertEqual(self.station.updates.snapshot()["channel"], channel)
                self.click("btnSettings")
                self.assertEqual(self.page.run("s_update_channel.value"), channel)
                # Another client edits an unrelated field while the dialog is open.
                self.station.config.idle_unload_minutes = 42
                self.page.run("s_context_size.value = 65536")
                self.click("btnSaveOnly")
                self.page.wait("!settingsModal.open")
                self.assertEqual(self.station.config.update_channel, channel)
                self.assertEqual(self.station.config.idle_unload_minutes, 42)
                self.click("btnSettings")
                self.assertEqual(self.page.run("s_context_size.value"), "65536")

    def test_edit_while_saving_keeps_dialog_open(self) -> None:
        self.page.run("""const original = fetch, submissions = [];
            let finish;
            window.fetch = (url, opts) => {
                if (url !== '/api/settings') return original(url, opts);
                submissions.push(JSON.parse(opts.body));
                return new Promise(resolve => { finish = () => resolve({ok: true, json: async () => ({})}); });
            };
            btnSettings.click();
            s_idle_unload_minutes.value = 27;
            btnSaveOnly.click();
            document.querySelector('[data-ctx="131072"]').click();
            finish()""")
        self.page.wait("!btnSaveOnly.disabled")
        self.assertTrue(self.page.run("settingsModal.open"))
        self.assertEqual(self.page.run("s_context_size.value"), "131072")
        self.page.run("btnSaveOnly.click(); finish()")
        self.page.wait("!settingsModal.open")
        first, second = self.page.run("submissions")
        self.assertEqual(first["idle_unload_minutes"], 27)
        self.assertNotIn("idle_unload_minutes", second)
        self.assertEqual(second["context_size"], 131072)

    def test_start_and_stop_follow_the_station_state(self) -> None:
        self.click("btnStart")
        self.page.wait("!document.getElementById('btnStop').classList.contains('hidden')", 60)
        self.assertTrue(self.page.run("document.getElementById('btnStart').classList.contains('hidden')"))
        self.click("btnStop")
        self.page.wait("document.getElementById('btnStop').classList.contains('hidden')", 60)

    def test_old_engine_versions_are_deleted_only_after_confirmation(self) -> None:
        updates = self.station.engine_updates
        updates.config = Config(storage_dir=self.station.config.storage_dir, check_updates=False)
        updates.seen = runtime_store.generation  # No scan of its own.
        self.addCleanup(setattr, updates, "config", self.station.config)
        self.addCleanup(setattr, updates, "surplus", [])
        actions = []
        for name in ("_clean", "_keep"):
            patcher = mock.patch.object(updates, name, side_effect=lambda listed, name=name: actions.append((name, listed)) or "Done")
            patcher.start()
            self.addCleanup(patcher.stop)
        updates.surplus = [{"id": "llama-cuda", "label": "<b>CUDA</b>", "names": ["b1", "b2", "tmpabcdefgh"],
                            "versions": 2, "bytes": 21 * 10**9, "new_bytes": 21 * 10**9}]
        self.page.wait("document.getElementById('cleanupDialog').open")
        text = self.page.run("document.getElementById('cleanupRows').textContent")
        self.assertEqual(text, "<b>CUDA</b> · 2 old versions, 1 unfinished download · 21.0 GB")
        self.assertEqual(self.page.run("document.getElementById('cleanupDelete').textContent"), "Delete 21.0 GB")
        self.page.run("document.getElementById('cleanupDialog').close()")
        self.page.wait("!document.getElementById('engineCleanup').classList.contains('hidden')")
        self.assertEqual(actions, [])
        self.page.run("new Promise(done => setTimeout(done, 2500))")
        self.assertFalse(self.page.run("document.getElementById('cleanupDialog').open"), "it asks once per visit")
        for button, action in (("cleanupKeep", "_keep"), ("cleanupDelete", "_clean")):
            with self.subTest(button):
                self.page.wait("!document.getElementById('engineCleanupOpen').disabled")
                self.click("engineCleanupOpen")
                self.click(button)
                self.page.wait("!document.getElementById('cleanupDialog').open")
                deadline = time.monotonic() + 10
                listed = {"llama-cuda": ["b1", "b2", "tmpabcdefgh"]}
                while (action, listed) not in actions and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertEqual(actions[-1:], [(action, listed)])

    def test_model_that_needs_setup_after_an_update_is_offered(self) -> None:
        setup = self.station.setup
        shown = "document.getElementById('upgradeBanner').offsetParent !== null"
        self.assertFalse(self.page.run(shown))
        before = (setup.state, setup.model_id, setup.upgrade)
        self.addCleanup(lambda: [setattr(setup, k, v) for k, v in zip(("state", "model_id", "upgrade"), before)])
        setup.state, setup.model_id = "needed", self.station.active_model_id
        setup.upgrade = "a 0.9 GB download and a conversion on this PC"
        self.page.wait(shown)
        self.assertIn(setup.upgrade, self.page.run("document.getElementById('upgradeDetail').textContent"))
        with mock.patch.object(self.station, "switch_model", return_value=(True, "Setup started")) as switch:
            self.click("btnUpgradeModel")
            deadline = time.monotonic() + 10
            while not switch.called and time.monotonic() < deadline:
                time.sleep(0.05)
        self.assertEqual(switch.call_args.args[0], self.station.active_model_id)
        self.assertTrue(switch.call_args.kwargs["auto_download"])
        setup.state = "done"
        self.page.wait("!(" + shown + ")")

    def test_model_that_is_not_kept_in_ram_is_no_engine_error(self) -> None:
        snapshot = self.station.supervisor.snapshot
        note = "Not kept in RAM, so the next load reads from disk."
        with mock.patch.object(self.station.supervisor, "snapshot", lambda: {**snapshot(), "park_note": note}):
            self.page.wait(f"document.getElementById('errorBanner').textContent === 'Model Unloaded: {note}'")

    def test_engine_errors_are_shown_as_text(self) -> None:
        self.addCleanup(setattr, self.station.supervisor, "error", self.station.supervisor.error)
        self.station.supervisor.error = "<img src=x id=injected onerror=\"document.title='owned'\">"
        self.page.wait("document.getElementById('errorBanner').textContent.includes('<img src=x')")
        self.assertIsNone(self.page.run("document.getElementById('injected')"))
        self.assertNotEqual(self.page.run("document.title"), "owned")

    def test_benchmark_run_button_recovers_after_failed_start_and_disabled_suite(self) -> None:
        self.page.run("""const original = fetch;
            window.bmPosts = [];
            const snap = {
                running: false, tune_enabled: false, suite: 'tune', progress: 'Ready',
                models: ['m1', 'm2'], batch: [], finished: 0, recheck: false, qualify: true,
                gpu: '0|Mock GPU', history: [], runs: 0, speeds: {}, tuning: [],
                issues: [{model: 'm1', stage: 'load', message: 'OOM'}],
                errors: ['OOM'], skipped: [],
                catalog: {m1: {title: 'Model 1', engine: 'llama'}, m2: {title: 'Model 2', engine: 'llama'}},
            };
            window.fetch = (url, opts) => {
                if (url === '/api/benchmark' && opts?.method === 'POST') {
                    window.bmPosts.push(JSON.parse(opts.body));
                    return Promise.resolve(new Response(
                        JSON.stringify({ok: false, error: 'busy', message: 'Benchmark already queued'}),
                        {status: 409, headers: {'Content-Type': 'application/json'}}));
                }
                if (url === '/api/benchmark') {
                    return Promise.resolve(new Response(JSON.stringify(snap),
                        {status: 200, headers: {'Content-Type': 'application/json'}}));
                }
                return original(url, opts);
            };
            tabBench.click()""")
        self.page.wait("document.querySelectorAll('#benchModels input[type=checkbox]').length === 2")
        self.assertTrue(self.page.run("bmTuneMode.disabled"))
        self.page.run("""const cb = document.querySelector('#benchModels input[type=checkbox]');
            cb.checked = true; cb.dispatchEvent(new Event('change', {bubbles: true}));
            benchRun.click()""")
        self.page.wait("toastStack.textContent.includes('Benchmark already queued')")
        self.page.wait("!benchRun.disabled")
        self.assertFalse(self.page.run("benchRun.disabled"))
        self.assertFalse(self.page.run("bmRetry.disabled"))
        # Retrying a prior autotune failure while tune_enabled is false must not check disabled #bmTuneMode.
        self.page.run("bmRetry.click()")
        self.page.wait("window.bmPosts.length === 2 && !bmRetry.disabled")
        self.assertFalse(self.page.run("bmTuneMode.checked"))
        self.assertFalse(self.page.run("window.bmPosts[1].tune"))

    def test_identical_multi_gpu_selection_uses_index_and_reverts_on_failure(self) -> None:
        snapshot = self.station.state_payload()
        gpus = [
            {"index": 0, "name": "NVIDIA GeForce RTX 5090", "short_name": "RTX 5090", "mem_total": 32768, "selected": True},
            {"index": 1, "name": "NVIDIA GeForce RTX 5090", "short_name": "RTX 5090", "mem_total": 32768, "selected": False},
        ]
        snapshot.update(all_gpus=gpus, gpu=gpus[0], gpu_selection={"auto": False, "backend": "cuda"})
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.page.wait("!gpuSelect.classList.contains('hidden') && gpuSelect.options.length === 3 && gpuSelect.value === '0'")
            self.assertEqual(self.page.run("[...gpuSelect.options].map(o => o.value)"), ["", "0", "1"])
            labels = self.page.run("[...gpuSelect.options].map(o => o.textContent)")
            self.assertIn("GPU 0: RTX 5090", labels[1])
            self.assertIn("GPU 1: RTX 5090", labels[2])
            self.assertEqual(self.page.run("gpuSelect.value"), "0")
            # Command Palette disambiguates identical GPUs and sends index string.
            self.page.run("""const original = fetch;
                window.gpuPosts = [];
                window.failGpu = false;
                window.fetch = (url, opts) => {
                    if (url === '/api/gpu' && opts?.method === 'POST') {
                        window.gpuPosts.push(JSON.parse(opts.body));
                        if (window.failGpu) {
                            return Promise.resolve(new Response(
                                JSON.stringify({ok: false, error: 'gpu_busy', message: 'GPU 1 is busy'}),
                                {status: 500, headers: {'Content-Type': 'application/json'}}));
                        }
                        return Promise.resolve(new Response(JSON.stringify({ok: true}),
                            {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    return original(url, opts);
                }""")
            self.click("statusPill")
            self.page.wait("cmdDialog.open")
            self.page.run("""const item = [...cmdList.querySelectorAll('.cmd-item')].find(el => el.textContent.includes('GPU 1: RTX 5090'));
                item.click()""")
            self.page.wait("window.gpuPosts.length === 1")
            self.assertEqual(self.page.run("window.gpuPosts[0]"), {"match": "1"})
            # Failed GPU switch must revert #gpuSelect back to the active GPU.
            self.page.run("""window.failGpu = true;
                gpuSelect.value = '1';
                gpuSelect.dispatchEvent(new Event('change'))""")
            self.page.wait("toastStack.textContent.includes('GPU 1 is busy')")
            self.assertEqual(self.page.run("gpuSelect.value"), "0")

    def test_catalog_refresh_deduplicates_and_discards_stale_responses(self) -> None:
        self.click("tabStudio")
        self.page.run("""const original = fetch;
            window.catCalls = [];
            window.catResolvers = [];
            window.holdCatalog = false;
            window.fetch = (url, opts) => {
                if (url === '/api/library/scan') {
                    return Promise.resolve(new Response(JSON.stringify({models_count: 0}),
                        {status: 200, headers: {'Content-Type': 'application/json'}}));
                }
                if (url.startsWith('/api/catalog')) {
                    window.catCalls.push(url);
                    if (window.holdCatalog) {
                        return new Promise(resolve => window.catResolvers.push(items => resolve(
                            new Response(JSON.stringify({items}),
                                {status: 200, headers: {'Content-Type': 'application/json'}}))));
                    }
                    return Promise.resolve(new Response(JSON.stringify({items: []}),
                        {status: 200, headers: {'Content-Type': 'application/json'}}));
                }
                return original(url, opts);
            };
            btnRescan.click()""")
        # Empty the catalog first so subsequent polls hit the !state.catalog.length path.
        self.page.wait("window.catCalls.length === 1 && modelCountText.textContent === '0 models'")
        self.page.run("window.catCalls = []; window.holdCatalog = true")
        self.poll()
        self.page.wait("window.catCalls.length === 1")
        # Initial empty-catalog fetch uses warm cache (no ?refresh=1) and coalesces duplicate polls.
        self.assertEqual(self.page.run("window.catCalls"), ["/api/catalog"])
        self.poll()
        self.page.run("new Promise(r => setTimeout(r, 150))")
        self.assertEqual(self.page.run("window.catCalls"), ["/api/catalog"])
        # A forced refresh supersedes the in-flight warm fetch.
        self.page.run("btnRescan.click()")
        self.page.wait("window.catCalls.length === 2")
        self.assertEqual(self.page.run("window.catCalls[1]"), "/api/catalog?refresh=1")
        def make_item(mid: str, title: str) -> dict:
            return {
                "id": mid, "title": title, "short": title, "family": "qwen4", "family_label": "Qwen4",
                "category": "standard", "category_label": "Standard", "engine": "llama_cuda", "engine_label": "llama.cpp",
                "quant_badge": "Q4", "tagline": "", "why_choose": "", "best_for": "", "tradeoff": "",
                "fits_gpu": True, "ready": True, "installed": True, "vram_gib": 8.0, "kv_gib": 1.0,
                "context_fit_gpu": 32768, "total_gb": 8.0, "missing_gb": 0, "reused_gb": 0, "files": [],
            }
        # Resolve newer forced fetch first, then older stale fetch; newer data must win.
        self.page.run(f"window.catResolvers[1]({json.dumps([make_item('newer-m', 'Newer Model')])})")
        self.page.wait("modelList.textContent.includes('Newer Model')")
        self.page.run(f"window.catResolvers[0]({json.dumps([make_item('stale-m', 'Stale Model')])})")
        self.page.run("new Promise(r => setTimeout(r, 100))")
        self.assertTrue(self.page.run("modelList.textContent.includes('Newer Model')"))
        self.assertFalse(self.page.run("modelList.textContent.includes('Stale Model')"))

    def test_settings_plan_and_routes_discard_stale_and_cancel_on_close(self) -> None:
        self.page.run("""const original = fetch;
            window.planResolvers = [];
            window.routeResolvers = [];
            window.fetch = (url, opts) => {
                if (url === '/api/plan') {
                    return new Promise(resolve => window.planResolvers.push(data => resolve(
                        new Response(JSON.stringify(data),
                            {status: 200, headers: {'Content-Type': 'application/json'}}))));
                }
                if (url === '/api/routing') {
                    return new Promise(resolve => window.routeResolvers.push(data => resolve(
                        new Response(JSON.stringify(data),
                            {status: 200, headers: {'Content-Type': 'application/json'}}))));
                }
                return original(url, opts);
            };
            btnSettings.click()""")
        self.page.wait("window.planResolvers.length === 1")
        # Trigger a second plan request, resolve #2 first, then resolve stale #1.
        self.page.run("btnCancelSettings.click(); btnSettings.click()")
        self.page.wait("window.planResolvers.length === 2")
        self.page.run("window.planResolvers[1]({ok: true, model_id: 'm', summary: 'NEW PLAN'})")
        self.page.wait("settingsPlanText.textContent.includes('NEW PLAN')")
        self.page.run("window.planResolvers[0]({ok: true, model_id: 'm', summary: 'STALE PLAN'})")
        self.page.run("new Promise(r => setTimeout(r, 100))")
        self.assertIn("NEW PLAN", self.page.run("settingsPlanText.textContent"))
        # Closing the modal cancels a pending debounced planTimer.
        self.page.run("""s_slots.value = '3';
            s_slots.dispatchEvent(new Event('change', {bubbles: true}));
            btnCancelSettings.click()""")
        self.page.run("new Promise(r => setTimeout(r, 300))")
        self.assertEqual(self.page.run("window.planResolvers.length"), 2)
        # Stale /api/routing responses must not overwrite newer routing state or run after close.
        self.page.run("btnAgentsSettings.click()")
        self.page.wait("window.routeResolvers.length === 1")
        self.page.run("btnCancelSettings.click(); btnAgentsSettings.click()")
        self.page.wait("window.routeResolvers.length === 2")
        self.page.run("""const mk = id => ({
                automatic: true,
                profiles: {'station/auto': {models: [id], priority: 'normal', fallback: true, gpu: 'auto'}},
                models: [{id, context: 8192, slots: 1}], gpus: []
            });
            window.routeResolvers[1](mk('fresh-route'))""")
        self.page.wait("routeFirst.value === 'fresh-route'")
        self.page.run("""window.routeResolvers[0]({
                automatic: true,
                profiles: {'station/auto': {models: ['stale-route'], priority: 'normal', fallback: true, gpu: 'auto'}},
                models: [{id: 'stale-route', context: 8192, slots: 1}], gpus: []
            })""")
        self.page.run("new Promise(r => setTimeout(r, 100))")
        self.assertEqual(self.page.run("routeFirst.value"), "fresh-route")
        self.assertFalse(self.page.run("profileAlias.disabled"))

    def test_toasts_stack_above_settings_modal_and_autotune_errors_show(self) -> None:
        self.click("btnSettings")
        self.page.wait("settingsModal.open")
        self.page.run("""const original = fetch;
            window.fetch = (url, opts) => {
                if (url === '/api/autotune') {
                    return Promise.resolve(new Response(
                        JSON.stringify({ok: false, error: 'forbidden', message: 'Remote autotune requires an API key'}),
                        {status: 403, headers: {'Content-Type': 'application/json'}}));
                }
                return original(url, opts);
            };
            btnApplyAutotune.click()""")
        self.page.wait("autotuneReasons.textContent.includes('Remote autotune requires an API key')")
        self.page.wait("toastStack.textContent.includes('Remote autotune requires an API key')")
        self.assertEqual(self.page.run("toastStack.getAttribute('popover')"), "manual")
        self.assertTrue(self.page.run("toastStack.matches(':popover-open')"))
        # Popover clears default UA chrome and sits pinned bottom-right in the top layer above <dialog>.
        style = self.page.run("""(() => {
            const st = getComputedStyle(toastStack);
            const r = toastStack.querySelector('.toast-item').getBoundingClientRect();
            return {
                position: st.position, right: st.right, bottom: st.bottom,
                background: st.backgroundColor, border: st.borderTopWidth,
                padding: st.paddingTop, margin: st.marginTop,
                visible: r.width > 0 && r.height > 0 && r.right <= innerWidth && r.bottom <= innerHeight,
            };
        })()""")
        self.assertEqual(style, {
            "position": "fixed", "right": "18px", "bottom": "18px",
            "background": "rgba(0, 0, 0, 0)", "border": "0px",
            "padding": "0px", "margin": "0px", "visible": True,
        })
        # Once the toast expires, the manual popover closes cleanly.
        self.page.wait("!toastStack.matches(':popover-open')", 10)

    def test_reset_model_settings_guards_against_close_and_disables_in_flight(self) -> None:
        selected = self.page.run("document.querySelector('.m-row').dataset.mid")
        snapshot = self.station.state_payload()
        snapshot["active_model_id"] = selected
        snapshot["settings"]["model_settings"][selected] = {"context_size": 65536}
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.click("btnSettings")
            self.page.wait("settingsModal.open && !btnResetModelSettings.disabled")
            self.page.run("""const original = fetch;
                window.finishReset = null;
                window.fetch = (url, opts) => {
                    if (url === '/api/settings' && opts?.method === 'POST') {
                        return new Promise(resolve => {
                            window.finishReset = () => resolve(new Response(JSON.stringify({ok: true}),
                                {status: 200, headers: {'Content-Type': 'application/json'}}));
                        });
                    }
                    return original(url, opts);
                };
                btnResetModelSettings.click()""")
            self.assertTrue(self.page.run("btnResetModelSettings.disabled"))
            self.click("btnCancelSettings")
            self.assertFalse(self.page.run("settingsModal.open"))
            snapshot["settings"]["model_settings"].pop(selected, None)
            self.page.run("window.finishReset()")
            self.page.wait("toastStack.textContent.includes('to Auto defaults')")
            self.assertFalse(self.page.run("settingsModal.open"))

    def test_profile_apply_loaded_false_and_inspect_model_updates(self) -> None:
        self.click("tabStudio")
        selected = self.page.run("document.querySelector('.m-row:not(.too-large)').dataset.mid")
        snapshot = self.station.state_payload()
        snapshot.update(
            active_model_id=selected,
            recommendation={"model_id": selected, "model_short": "Sel"},
            qwen4_profiles=[{"id": "p_test", "model_id": selected, "name": "Test Prof", "active": False, "ok": True, "ready": True}],
        )
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.page.wait("!!document.querySelector('[data-q4-apply=\"p_test\"]')")
            self.page.run("""const original = fetch;
                window.presetLoaded = false;
                window.stateUrls = [];
                window.fetch = (url, opts) => {
                    if (url.startsWith('/api/state')) window.stateUrls.push(url);
                    if (url === '/api/preset') {
                        return Promise.resolve(new Response(JSON.stringify({
                            ok: true, model_id: """ + json.dumps(selected) + """, loaded: window.presetLoaded,
                            message: window.presetLoaded ? 'Loaded OK' : 'Engine refused to start'
                        }), {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    if (url.startsWith('/api/presets')) {
                        return Promise.resolve(new Response(JSON.stringify({
                            ok: true,
                            gpu_preset: {
                                ok: true, gpu: '0|Mock', model_id: """ + json.dumps(selected) + """,
                                model_short: 'Sel', configured: true, ready: true,
                                plan: {context: 32768, slots: 1, needed_gib: 10}
                            }
                        }), {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    if (url === '/api/switch') {
                        return Promise.resolve(new Response(JSON.stringify({ok: true, message: 'Switching'}),
                            {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    return original(url, opts);
                };
                document.querySelector('[data-q4-apply="p_test"]').click()""")
            self.page.wait("!!toastStack.querySelector('.toast-item.bad')")
            self.assertIn("Engine refused to start", self.page.run("toastStack.textContent"))
            self.assertEqual(self.page.run(VISIBLE_VIEWS), ["viewStudio"])
            self.assertFalse(self.page.run("document.querySelector('[data-q4-apply=\"p_test\"]').disabled"))
            # Successful profile load sets state.inspectModel and jumps to Telemetry.
            self.page.run("window.stateUrls = []; window.presetLoaded = true; document.querySelector('[data-q4-apply=\"p_test\"]').click()")
            self.page.wait("document.getElementById('viewTelemetry').offsetParent !== null")
            self.page.wait(f"window.stateUrls.some(u => u.includes('inspect={selected}'))")
            # btnLoadIdeal /api/switch path also sets state.inspectModel.
            self.click("tabStudio")
            self.page.run("window.stateUrls = []; btnLoadIdeal.click()")
            self.page.wait("document.getElementById('viewTelemetry').offsetParent !== null")
            self.page.wait(f"window.stateUrls.some(u => u.includes('inspect={selected}'))")
            # inspectRunningModel and Overview runPreset('monitor') both trigger pollState with inspect=.
            snapshot["qwen4_profiles"][0]["active"] = True
            snapshot["residency"] = {
                "enabled": True,
                "loaded": [{"id": "worker-x", "model": selected, "state": "running", "context": 32768, "slots": 1}],
                "parked": [],
            }
            self.click("tabStudio")
            self.poll()
            self.page.wait("document.querySelector('[data-q4-apply=\"p_test\"]').textContent === 'Telemetry'")
            self.page.run("window.stateUrls = []; document.querySelector('[data-q4-apply=\"p_test\"]').click()")
            self.page.wait("document.getElementById('viewTelemetry').offsetParent !== null")
            self.page.wait("window.stateUrls.some(u => u.includes('inspect=worker-x'))")
            self.click("tabHome")
            self.page.wait("runPreset.dataset.action === 'monitor'")
            self.page.run("window.stateUrls = []; runPreset.click()")
            self.page.wait("document.getElementById('viewTelemetry').offsetParent !== null")
            self.page.wait("window.stateUrls.some(u => u.includes('inspect=worker-x'))")

    def test_load_selected_button_recovers_after_failed_retry(self) -> None:
        self.click("tabStudio")
        selected = self.page.run("document.querySelector('.m-row:not(.too-large)').dataset.mid")
        self.page.run(f"""document.querySelector('.m-row[data-mid="{selected}"]').click()""")
        snapshot = self.station.state_payload()
        snapshot.update(active_model_id=selected, server={"state": "error", "model_id": selected, "error": "Crashed"}, residency={})
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.poll()
            self.page.wait("!btnLoadSelected.disabled")
            self.page.run("""const original = fetch;
                window.fetch = (url, opts) => {
                    if (url === '/api/switch') {
                        return Promise.resolve(new Response(JSON.stringify({ok: true, message: 'Retrying'}),
                            {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    return original(url, opts);
                };
                btnLoadSelected.click()""")
            self.page.wait("document.getElementById('viewTelemetry').offsetParent !== null")
            self.click("tabStudio")
            self.assertFalse(self.page.run("btnLoadSelected.disabled"))

    def test_overview_preset_refreshes_on_model_settings_pool_and_residency_changes(self) -> None:
        snapshot = self.station.state_payload()
        snapshot["settings"]["model_settings"] = {}
        snapshot["settings"]["values"]["pool_reserve_mib"] = 512
        snapshot["residency"] = {"enabled": True, "loaded": [], "parked": [{"id": "parked-1", "model": "custom-model", "state": "parked", "locked_bytes": 1024}]}
        with mock.patch.object(self.station, "state_payload", return_value=snapshot):
            self.page.run("""const original = fetch;
                window.presetRequests = 0;
                window.fetch = (url, opts) => {
                    if (url.startsWith('/api/presets')) {
                        window.presetRequests += 1;
                        return Promise.resolve(new Response(JSON.stringify({
                            ok: true,
                            gpu_preset: {
                                ok: true, gpu: '0|Mock', model_id: 'custom-model', model_short: 'Custom',
                                configured: true, ready: true, plan: {context: 32768, slots: 1, needed_gib: 10}
                            }
                        }), {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    if (url === '/api/pool') {
                        return Promise.resolve(new Response(JSON.stringify({ok: true}),
                            {status: 200, headers: {'Content-Type': 'application/json'}}));
                    }
                    return original(url, opts);
                }""")
            self.poll()
            self.page.wait("window.presetRequests === 1 && autoPlan.textContent.includes('Custom')")
            # Unchanged poll must NOT double-fetch even after preset.model_id is populated.
            self.poll()
            self.page.run("new Promise(r => setTimeout(r, 100))")
            self.assertEqual(self.page.run("window.presetRequests"), 1)
            # Non-recommended preset model setting change invalidates cache.
            snapshot["settings"]["model_settings"]["custom-model"] = {"context_size": 65536}
            self.poll()
            self.page.wait("window.presetRequests === 2")
            # Global pool_reserve_mib change invalidates cache.
            snapshot["settings"]["values"]["pool_reserve_mib"] = 1024
            self.poll()
            self.page.wait("window.presetRequests === 3")
            # Pool residency change invalidates cache.
            snapshot["residency"]["loaded"] = [{"id": "w1", "model": "custom-model", "state": "running"}]
            self.poll()
            self.page.wait("window.presetRequests === 4")
            # memoryAction explicitly invalidates presetKey even if snapshot stays identical.
            self.page.wait("!btnFreeAllRam.classList.contains('hidden')")
            self.click("btnFreeAllRam")
            self.page.wait("window.presetRequests === 5")


if __name__ == "__main__":
    unittest.main()
