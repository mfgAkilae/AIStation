"""Proof of origin of release files, checked against the real bundle that GitHub signed for v2.5.1."""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from ai_station import provenance
from ai_station.provenance import ProvenanceError, verify

BUNDLE = Path(__file__).parent / "data" / "v2.5.1.sigstore.json"
SETUP = ("AI-Station-Setup-2.5.1.exe", "fc36ce6c26d2c8eb1bd7925eb307d71767b3ea211fc36e9098ea4fe00bc26557")
APPIMAGE = ("AI-Station-2.5.1-x86_64.AppImage", "d0b69bb0173599a7bb632f43895b79b229af22696816caf9a3d6c4c50956ec85")


class ProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = BUNDLE.read_text(encoding="utf-8")
        self.bundle = json.loads(self.text)

    def changed(self, *path, value=None, flip: int | None = None) -> str:
        """The bundle with one value replaced, or with one bit of a base64 value flipped."""
        bundle = copy.deepcopy(self.bundle)
        parent = bundle
        for key in path[:-1]:
            parent = parent[key]
        if flip is not None:
            raw = bytearray(base64.b64decode(parent[path[-1]]))
            raw[flip] ^= 1
            value = base64.b64encode(raw).decode()
        parent[path[-1]] = value
        return json.dumps(bundle)

    def test_real_release_files_are_accepted(self) -> None:
        verify(self.text, "v2.5.1", *SETUP)
        verify(self.text.encode(), "v2.5.1", APPIMAGE[0], APPIMAGE[1].upper())

    def test_other_files_and_releases_are_rejected(self) -> None:
        cases = {
            "replaced file": ("v2.5.1", SETUP[0], "0" * 64),
            "swapped platform": ("v2.5.1", SETUP[0], APPIMAGE[1]),
            "old build offered as a new version": ("v9.0.0", "AI-Station-Setup-9.0.0.exe", SETUP[1]),
            "tag prefix": ("v2.5", *SETUP),
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(ProvenanceError):
                verify(self.text, *args)

    def test_other_repositories_and_workflows_are_rejected(self) -> None:
        for constant, value in (("REPOSITORY", "https://github.com/someone/AIStation"), ("REPOSITORY_ID", "1"),
                                ("ISSUER", "https://example.com"),
                                ("WORKFLOW", f"{provenance.REPOSITORY}/.github/workflows/ci.yml")):
            with self.subTest(constant), mock.patch.object(provenance, constant, value):
                with self.assertRaises(ProvenanceError):
                    verify(self.text, "v2.5.1", *SETUP)

    def test_keys_other_than_the_pinned_ones_are_rejected(self) -> None:
        # The key of the other curve stands in for a foreign key. Both are valid keys.
        swapped = {"AUTHORITY_KEY": provenance.LOG_KEY, "LOG_KEY": provenance.AUTHORITY_KEY}
        for constant, value in swapped.items():
            with self.subTest(constant), mock.patch.object(provenance, constant, value):
                with self.assertRaises(ProvenanceError):
                    verify(self.text, "v2.5.1", *SETUP)

    def test_every_signed_part_is_protected(self) -> None:
        entry = ("verificationMaterial", "tlogEntries", 0)
        parts = {
            "certificate": ("verificationMaterial", "certificate", "rawBytes"),
            "statement": ("dsseEnvelope", "payload"),
            "signature": ("dsseEnvelope", "signatures", 0, "sig"),
            "log entry": (*entry, "canonicalizedBody"),
            "log signature": (*entry, "inclusionPromise", "signedEntryTimestamp"),
        }
        for name, path in parts.items():
            for position in (5, 40, -3):
                with self.subTest(part=name, position=position), self.assertRaises(ProvenanceError):
                    verify(self.changed(*path, flip=position), "v2.5.1", *SETUP)
        for field in ("integratedTime", "logIndex"):
            with self.subTest(field), self.assertRaises(ProvenanceError):
                verify(self.changed(*entry, field, value="1798021905"), "v2.5.1", *SETUP)

    def test_signature_outside_the_certificate_lifetime_is_rejected(self) -> None:
        real = provenance._Certificate

        class Expired(real):
            def __init__(self, der: bytes) -> None:
                super().__init__(der)
                self.not_after = self.not_before - 1

        with mock.patch.object(provenance, "_Certificate", Expired):
            with self.assertRaisesRegex(ProvenanceError, "outside the validity"):
                verify(self.text, "v2.5.1", *SETUP)

    def test_damaged_input_never_raises_anything_else(self) -> None:
        cases = ["", "[]", "null", "{}", "<html>", '{"verificationMaterial": 3}', b"\xff\xfe",
                 "[" * 100_000,
                 self.changed("verificationMaterial", "tlogEntries", value=[]),
                 self.changed("dsseEnvelope", "signatures", value=[]),
                 self.changed("dsseEnvelope", "payload", value="not base64!"),
                 self.changed("verificationMaterial", "certificate", "rawBytes", value="MAA=")]
        for case in cases:
            with self.subTest(case[:40]), self.assertRaises(ProvenanceError):
                verify(case, "v2.5.1", *SETUP)

    def test_curve_parameters_are_consistent(self) -> None:
        for _, prime, a, b, order, (x, y) in provenance._CURVES.values():
            self.assertEqual((y * y - x * x * x - a * x - b) % prime, 0)
            total = None
            for bit in bin(order)[2:]:
                total = provenance._add(total, total, prime, a)
                if bit == "1":
                    total = provenance._add(total, (x, y), prime, a)
            self.assertIsNone(total)

    def test_command_line_checks_the_files_themselves(self) -> None:
        with self.assertRaises(ProvenanceError), contextlib.redirect_stdout(io.StringIO()):
            provenance.main(["v2.5.1", str(BUNDLE), __file__])


if __name__ == "__main__":
    unittest.main()
