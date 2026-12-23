"""Offline dashboard artwork and GPU family selection."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import unittest
import urllib.error
import urllib.request

from ai_station import app
from ai_station.config import Config
from ai_station.hardware import _AMD_PCI_IDS
from tests.isolation import isolated_env


ROOT = Path(__file__).resolve().parents[1] / "ai_station"
IMAGES = ROOT / "gpu_images"


class GPUImageTests(unittest.TestCase):
    def test_dashboard_only_serves_bundled_webp_images(self):
        with isolated_env():
            station = app.Station(Config(mock=True, station_port=0, open_window=False, scan_dirs=[]))
            self.addCleanup(station.shutdown)
            server = app.make_http_server(station)
            self.addCleanup(server.server_close)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            base = f"http://127.0.0.1:{server.server_port}/gpu-images/"
            images = list(IMAGES.glob("*.webp"))
            self.assertTrue(images)
            for image in images:
                with self.subTest(image=image.name), urllib.request.urlopen(base + image.name, timeout=5) as r:
                    self.assertEqual(r.headers.get_content_type(), "image/webp")
                    data = r.read()
                    self.assertEqual(data, image.read_bytes())
                    self.assertEqual(data[:4], b"RIFF")
                    self.assertEqual(data[8:12], b"WEBP")
            for path in ("missing.webp", "../dashboard.html", "%2e%2e/app.py"):
                with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(base + path, timeout=5)
                self.assertEqual(error.exception.code, 404)
                error.exception.close()

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise dashboard JavaScript")
    def test_dashboard_scripts_parse(self):
        html = (ROOT / "dashboard.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
        self.assertTrue(scripts)
        for script in scripts:
            subprocess.run(["node", "--check", "-"], input=script, text=True, encoding="utf-8",
                           capture_output=True, check=True, timeout=60)

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise dashboard JavaScript")
    def test_dashboard_matches_driver_names_to_images(self):
        cases = {
            "NVIDIA GeForce RTX 5090": "rtx-50",
            "RTX 5070 Ti": "geforce",
            "RTX 4090": "rtx-40",
            "NVIDIA GeForce RTX 4070 Ti SUPER": "geforce",
            "RTX 3080 Ti": "rtx-30",
            "RTX 3060": "geforce-dual",
            "GeForce RTX 2080 Ti": "rtx-20",
            "GeForce GTX 1080 Ti": "gtx",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "quadro",
            "NVIDIA RTX A6000": "quadro",
            "NVIDIA H100 PCIe": "compute",
            "NVIDIA GeForce RTX 4090 Laptop GPU": "chip",
            "AMD Radeon RX 6800 XT": "rx-6000",
            "AMD Radeon RX 7900 XT/XTX": "rx-7000",
            "AMD Radeon RX 9070 XT": "rx-9000",
            "AMD Radeon RX 7600": "radeon-dual",
            "AMD Radeon PRO W7900": "radeon-pro",
            "AMD Radeon AI PRO R9700": "radeon-pro",
            "AMD Radeon 8060S (Strix Halo)": "chip",
            "AMD gfx1151": "chip",
            "Intel(R) Arc(TM) B580 Graphics": "arc",
            "Intel Arc A770": "arc",
            "../unknown": "",
            None: "",
        }
        html = (ROOT / "dashboard.html").read_text(encoding="utf-8")
        selector = html[html.index("function gpuImage("):html.index("function renderGpuArt(")]
        cards = [{"name": name} if name else None for name in cases]
        cards.extend({"name": name} for name in _AMD_PCI_IDS.values())
        cards.append({"name": "AMD Radeon(TM) Graphics", "discrete": False, "role": "integrated"})
        integrated = len(cards) - 1
        variants = [
            ("RTX 5090", "ZOTAC GAMING SOLID OC", "rtx-5090-solid", "water-5090-solid"),
            ("RTX 5090", "ASUS TUF Gaming OC", "rtx-5090-tuf", "water-5090-tuf"),
            ("RTX 5090", "ASUS ROG Astral", "rtx-5090-astral", "water-5090-astral"),
            ("RTX 5090", None, "rtx-50", "water-blackwell"),
            ("RTX 3080 Ti", None, "rtx-30", "water-geforce"),
            ("AMD Radeon RX 7900 XTX", None, "rx-7000", "water-radeon"),
            ("Intel Arc B580", None, "arc", "water"),
            ("RTX 5090 Laptop GPU", None, "chip", "chip"),
        ]
        for name, board, _, _ in variants:
            cards.extend([{"name": name, "board": board}, {"name": name, "board": board, "cooling": "loop"}])
        script = selector + "\nconsole.log(JSON.stringify(" + json.dumps(cards) + ".map(gpuImage)));"
        result = subprocess.run(["node", "-"], input=script, text=True, capture_output=True, check=True, timeout=60)
        actual = json.loads(result.stdout)
        self.assertEqual(actual[:len(cases)], list(cases.values()))
        self.assertTrue(all(actual[len(cases):]))
        self.assertEqual(actual[integrated], "chip")
        self.assertEqual(actual[integrated + 1:], [image for row in variants for image in row[2:]])
        self.assertEqual(set(actual) - {""}, {image.stem for image in IMAGES.glob("*.webp")})
