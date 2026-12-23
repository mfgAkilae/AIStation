"""The real dashboard in a headless browser against a simulated station."""

from __future__ import annotations

import threading
import unittest
import urllib.request

from ai_station import app
from ai_station.config import Config
from tests.browser import Page, find_browser
from tests.isolation import isolated_env

VISIBLE_VIEWS = "[...document.querySelectorAll('.nav-tab')].map(t => t.id.replace('tab', 'view'))" \
                ".filter(id => document.getElementById(id).offsetParent !== null)"


@unittest.skipUnless(find_browser(), "Chrome or Edge required to exercise the dashboard")
class DashboardBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        env = isolated_env()
        root = env.__enter__()
        cls.addClassCleanup(env.__exit__, None, None, None)
        cls.station = app.Station(Config(mock=True, station_port=0, open_window=False, scan_dirs=[],
                                         config_path=str(root / "ai-station.json")))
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

    def test_quick_switcher_opens_with_the_keyboard_and_filters(self) -> None:
        self.page.run("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'k', ctrlKey: true, bubbles: true}))")
        self.assertTrue(self.page.run("document.getElementById('cmdDialog').open"))
        self.page.run("(() => { const i = document.getElementById('cmdInput'); i.value = 'theme'; i.oninput(); })()")
        self.assertIn("theme", self.page.run("document.querySelector('.cmd-item').textContent").lower())
        before = self.page.run("document.documentElement.dataset.theme || ''")
        self.page.run("document.querySelector('.cmd-item').click()")
        self.assertNotEqual(self.page.run("document.documentElement.dataset.theme || ''"), before)

    def test_settings_are_saved_to_the_station(self) -> None:
        self.click("btnSettings")
        self.assertTrue(self.page.run("document.getElementById('settingsModal').open"))
        self.page.run("document.getElementById('s_idle_unload_minutes').value = 37")
        self.click("btnSaveOnly")
        self.page.wait("!document.getElementById('settingsModal').open")
        self.assertEqual(self.station.config.idle_unload_minutes, 37)

    def test_update_channel_can_be_switched(self) -> None:
        self.addCleanup(setattr, self.station.config, "update_channel", "")
        self.station.config.update_channel = "stable"  # The default depends on the version under test.
        for channel in ("beta", "stable"):
            with self.subTest(channel):
                # Saving closes the dialog before the page has fetched the new state, so reopen it until it is there.
                self.page.wait("(() => { document.getElementById('settingsModal').close();"
                               " document.getElementById('btnSettings').click();"
                               f" return document.getElementById('s_update_channel').value !== '{channel}'; }})()")
                self.page.run("(() => { const s = document.getElementById('s_update_channel');"
                              f" s.value = '{channel}'; s.dispatchEvent(new Event('change')); }})()")
                self.assertTrue(self.page.run("document.getElementById('updateChannelHelp').textContent"))
                self.click("btnSaveOnly")
                self.page.wait("!document.getElementById('settingsModal').open")
                self.assertEqual(self.station.config.update_channel, channel)
                self.assertEqual(self.station.updates.snapshot()["channel"], channel)

    def test_start_and_stop_follow_the_station_state(self) -> None:
        self.click("btnStart")
        self.page.wait("!document.getElementById('btnStop').classList.contains('hidden')", 60)
        self.assertTrue(self.page.run("document.getElementById('btnStart').classList.contains('hidden')"))
        self.click("btnStop")
        self.page.wait("document.getElementById('btnStop').classList.contains('hidden')", 60)

    def test_engine_errors_are_shown_as_text(self) -> None:
        self.addCleanup(setattr, self.station.supervisor, "error", self.station.supervisor.error)
        self.station.supervisor.error = "<img src=x id=injected onerror=\"document.title='owned'\">"
        self.page.wait("document.getElementById('errorBanner').textContent.includes('<img src=x')")
        self.assertIsNone(self.page.run("document.getElementById('injected')"))
        self.assertNotEqual(self.page.run("document.title"), "owned")


if __name__ == "__main__":
    unittest.main()
