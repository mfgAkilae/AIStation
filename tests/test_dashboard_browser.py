"""The real dashboard in a headless browser against a simulated station."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
