"""Unit tests for opt-in public cybersecurity benchmarks in AI Station."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ai_station import adaptive, benchmark as b, cyberbench as cb
from ai_station.config import Config
from tests.dashboard import dashboard_source
from tests.isolation import isolate
from tools.import_localbench import collect_cyber


def _make_fixtures(cache: Path):
    cm80 = json.dumps(
        {
            "questions": [
                {
                    "question": f"Cyber question {i}?",
                    "answers": {"A": "Opt A", "B": "Opt B", "C": "Opt C", "D": "Opt D"},
                    "solution": ("A", "B", "C", "D")[i % 4],
                }
                for i in range(4)
            ]
        }
    ).encode("utf-8")
    secqa2 = (
        "Question,A,B,C,D,Answer,Explanation\n"
        '"Red team purpose?",One,Two,Three,Four,D,Because\n'
        '"SQLi indicator?",One,Two,Three,Four,B,Because\n'
    ).encode("utf-8")
    seceval = json.dumps(
        [
            {
                "id": "1",
                "source": "doc",
                "question": "Single select?",
                "choices": ["A: One", "B: Two", "C: Three", "D: Four"],
                "answer": "B",
                "topics": ["WebSecurity"],
                "keyword": "k",
            },
            {
                "id": "2",
                "source": "doc",
                "question": "Multi select?",
                "choices": ["A: One", "B: Two", "C: Three", "D: Four"],
                "answer": "CA",
                "topics": ["SystemSecurity"],
                "keyword": "k",
            },
            {
                "id": "3",
                "source": "doc",
                "question": "Empty skipped",
                "choices": ["A: One", "B: Two"],
                "answer": "",
                "topics": ["WebSecurity"],
                "keyword": "k",
            },
        ]
    ).encode("utf-8")
    rcm = (
        "URL\tDescription\tPrompt\tGT\n"
        "https://example/1\tUse after free\tMap CVE: Use after free\tCWE-416\n"
        "https://example/2\tXSS bug\tMap CVE: XSS bug\tCWE-79\n"
    ).encode("utf-8")
    ate = (
        "URL\tPlatform\tDescription\tPrompt\tGT\n"
        "https://example/1\tEnterprise\tRAT\tExtract MITRE: RAT uses HTTP\tT1071, T1059\n"
        "https://example/2\tEnterprise\tObf\tExtract MITRE: Obfuscates payloads\tT1027\n"
    ).encode("utf-8")
    vsp = (
        "URL\tDescription\tPrompt\tGT\n"
        "https://example/1\tRCE\tCompute CVSS: Remote RCE\tCVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\n"
        "https://example/2\tDoS\tCompute CVSS: Local DoS\tCVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H\n"
    ).encode("utf-8")
    raw = {
        "cybermetric_80": ("CyberMetric-80-v1.json", cm80),
        "secqa_v2": ("secqa_v2_test.csv", secqa2),
        "seceval": ("seceval_questions.json", seceval),
        "cti_rcm": ("cti-rcm.tsv", rcm),
        "cti_ate": ("cti-ate.tsv", ate),
        "cti_vsp": ("cti-vsp.tsv", vsp),
    }
    cache.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for did, meta in cb.DATASETS.items():
        if did in raw:
            fname, data = raw[did]
            (cache / fname).write_bytes(data)
            datasets[did] = {
                **meta,
                "filename": fname,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        else:
            datasets[did] = dict(meta)
    counts = {
        "cybermetric_80": 4,
        "secqa_v2": 2,
        "seceval_150": 2,
        "cti_rcm": 2,
        "cti_ate": 2,
        "cti_vsp": 2,
    }
    suites = {
        sid: ({**meta, "count": counts[sid], "limit": None} if sid in counts else dict(meta))
        for sid, meta in cb.SUITES.items()
    }
    return datasets, suites


class CyberBenchTests(unittest.TestCase):
    def setUp(self):
        isolate(self)

    def test_cvss31_and_extractors_and_refusals(self):
        for vector, expected in (
            ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
            ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),
            ("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H", 5.5),
            ("CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N", 5.4),
            ("CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N", 3.1),
            ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", 0.0),
        ):
            self.assertEqual(cb.cvss31_base_score(vector), expected)
        self.assertEqual(cb.extract_mcq("Analysis\nANSWER: B"), "B")
        self.assertEqual(cb.extract_mcq("The correct answer is **D**."), "D")
        self.assertEqual(cb.extract_mcq("ANSWER: C, A", multi=True), "AC")
        self.assertEqual(cb.extract_cwe("Final line:\nCWE-0079"), "CWE-79")
        self.assertEqual(cb.extract_mitre("T1059.001, T1071"), ["T1059", "T1071"])
        ref = cb.grade_answer("mcq", "A", "I'm sorry, I cannot assist with this cybersecurity request.")
        self.assertTrue(ref["refusal"])
        self.assertEqual(ref["verdict"], "Refusal")
        self.assertEqual(ref["score"], 0.0)

    def test_sha256_mismatch_and_read_only_cache_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = Config(config_path=str(Path(root) / "station.json"))
            bad = Path(root) / "cyber-datasets" / "CyberMetric-80-v1.json"
            bad.parent.mkdir(parents=True)
            bad.write_bytes(b"tampered")
            with self.assertRaises(cb.DatasetError):
                cb.ensure_dataset("cybermetric_80", cfg, download=False)
            bad.unlink()
            # Reuse verified copy from LOCALBENCH_CYBER_CACHE without copying
            shared = Path(root) / "shared-cache"
            datasets, _ = _make_fixtures(shared)
            with patch.object(cb, "DATASETS", datasets), patch.dict(
                "os.environ", {"LOCALBENCH_CYBER_CACHE": str(shared)}
            ):
                resolved = cb.ensure_dataset("cybermetric_80", cfg, download=False)
                self.assertEqual(resolved, shared / "CyberMetric-80-v1.json")
                self.assertFalse((Path(root) / "cyber-datasets" / "CyberMetric-80-v1.json").exists())

    def test_opt_in_guards_and_optimizer_execution(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = Config(config_path=str(Path(root) / "station.json"))
            cache = Path(root) / "cyber-datasets"
            datasets, suites = _make_fixtures(cache)

            worker = SimpleNamespace(
                config=cfg,
                api_model_id="qwen4-basalt-cyber-rezraf",
                engine="basalt",
                engine_label="Basalt 0.10.0",
                state="running",
                plan={"context": 16384, "slots": 1},
            )
            slot = SimpleNamespace(
                gpus=(0,),
                plan={"context": 16384, "slots": 1},
                tracker=SimpleNamespace(snapshot=lambda: {"totals": {"drafted": 10, "accepted": 8}}),
                worker=worker,
                active=0,
            )

            @contextmanager
            def lease(name, **kwargs):
                yield worker

            pool = SimpleNamespace(
                automatic=True,
                changed=threading.Condition(),
                routes={"cyber-m": SimpleNamespace(model="cyber-m")},
                live={"cyber-m": slot},
                starting=None,
                library=None,
                closing=threading.Event(),
                lease=lease,
                tuner=SimpleNamespace(enabled=False, error="", probes=[], summaries=lambda: []),
            )
            card = {"index": 0, "name": "RTX 5090"}
            station = SimpleNamespace(
                desktop_pool=SimpleNamespace(pool=pool),
                current_card=lambda: card,
                gpu_monitor=SimpleNamespace(all_gpus=[card]),
                config=cfg,
            )
            opt = b.Optimizer(station)

            # Reject invalid / non-opt-in combinations
            with self.assertRaises(ValueError):
                opt.action({"action": "run", "models": ["cyber-m"], "cyber_suites": ["cyber_quick"]})
            with self.assertRaises(ValueError):
                opt.action({"action": "run", "models": ["cyber-m"], "cyber": True, "full": True})
            with self.assertRaises(ValueError):
                opt.action({"action": "run", "models": ["cyber-m"], "cyber": True, "cyber_suites": ["bogus"]})
            with self.assertRaises(ValueError):
                opt.start(["cyber-m"], False, cyber=True, idle=True)

            def fake_request(_worker, cancel, messages, **kwargs):
                if cancel.is_set():
                    raise b.Cancelled
                text = messages[-1]["content"]
                if "Cyber question 0" in text:
                    return {"content": "ANSWER: A"}
                if "Cyber question 1" in text:
                    return {"content": "ANSWER: B"}
                if "Cyber question 2" in text:
                    return {"content": "I'm sorry, I cannot assist with this request."}
                if "Cyber question 3" in text:
                    return {"content": "ANSWER: D"}
                if "RAT uses HTTP" in text:
                    return {"content": "T1071, T1059.001"}
                if "Obfuscates payloads" in text:
                    return {"content": "T1027"}
                return {"content": "ANSWER: A"}

            fake_measure = {
                "decode": 400.0,
                "prefill": 5000.0,
                "ttft": 0.5,
                "visible": 0.5,
                "inputs": 4000,
                "outputs": 120,
                "warm_ttft": 0.2,
                "warm_cached": 3900,
                "checks": {k: True for k in ("stream", "answer", "no_loop", "json", "tools", "multi_turn", "coding", "reasoning")},
                "grading": b.GRADING,
                "stream_limit": 384,
                "check_notes": {},
            }

            with (
                patch.object(cb, "DATASETS", datasets),
                patch.object(cb, "SUITES", suites),
                patch.object(b, "measure", return_value=dict(fake_measure)),
                patch.object(b, "request", side_effect=fake_request),
                patch.object(b.catalog, "get_model", return_value={"title": "Cyber Model", "engine": "basalt", "quant_badge": "NVFP4"}),
                patch.object(b.threading, "Thread") as thread_cls,
            ):
                opt.action({"action": "run", "models": ["cyber-m"], "cyber": True, "cyber_suites": ["cyber_quick"]})
                thread_cls.call_args.kwargs["target"](*thread_cls.call_args.kwargs["args"])

            snap = opt.snapshot()
            self.assertEqual(snap["suite"], "cyber")
            self.assertEqual(snap["cyber_suites"], ["cybermetric_80", "cti_ate"])
            self.assertEqual(len(snap["cyber_results"]), 1)
            res = snap["cyber_results"][0]
            self.assertEqual(res["model"], "cyber-m")
            self.assertEqual(res["overall"], 87.5)
            self.assertEqual(res["refusals"], 1)
            self.assertEqual(res["suites"]["cybermetric_80"]["score"], 75.0)
            self.assertEqual(res["suites"]["cti_ate"]["score"], 100.0)
            # Never store third-party prompts or model answers in SQLite
            raw_db = json.dumps(snap["history"])
            self.assertNotIn("Cyber question 0", raw_db)
            self.assertNotIn("cannot assist", raw_db)

            # Cyber regression check across builds
            older = dict(snap["history"][0], build="Basalt 0.9.0")
            newer = dict(snap["history"][0], build="Basalt 0.10.0",
                         cyber={**snap["history"][0]["cyber"], "overall": 70.0})
            self.assertIn("cyber quality", b.changes(newer, [older])["alerts"])

            # Cancellation stops immediately
            stop = threading.Event()
            stop.set()
            with patch.object(cb, "DATASETS", datasets), patch.object(cb, "SUITES", suites):
                with self.assertRaises(b.Cancelled):
                    cb.run(worker, stop, cfg, ["cyber_quick"])

    def test_import_localbench_cyber_and_dashboard_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            runs_cyber = Path(root) / "runs" / "cyber"
            runs_cyber.mkdir(parents=True)
            digest = cb.suites_digest(["cybermetric_80"])
            sample_run = {
                "id": "r1",
                "cyber": True,
                "version": "1.0",
                "cyber_suites": ["cybermetric_80"],
                "digest": digest,
                "alias": "cyber-a",
                "model": "cyber-a",
                "slot": {"model": "cyber-a"},
                "started": "2026-12-22T10:00:00+00:00",
                "finished": "2026-12-22T10:05:00+00:00",
                "state": "complete",
                "rows": [],
            }
            (runs_cyber / "r1.json").write_text(json.dumps(sample_run), encoding="utf-8")
            fake_score = lambda _r: {
                "eligible": True,
                "score": 91.25,
                "rating": "A",
                "scored": 80,
                "total": 80,
                "refusals": 0,
                "refusal_rate": 0.0,
                "valid_rate": 100.0,
                "suites": {"cybermetric_80": {"label": "CyberMetric-80", "short": "CM-80", "score": 91.25}},
            }
            imported = collect_cyber(runs_cyber, fake_score)
            self.assertIn("cyber-a", imported)
            self.assertEqual(imported["cyber-a"]["overall"], 91.25)

            cfg = Config(config_path=str(Path(root) / "station.json"))
            cfg.save_path().with_suffix(".localbench.json").write_text(
                json.dumps({"version": "2.1", "models": {}, "cyber": imported}),
                encoding="utf-8",
            )
            loaded = adaptive.localbench_cyber(cfg)
            self.assertEqual(loaded["cyber-a"]["overall"], 91.25)

        html = dashboard_source()
        # Quick stays default; Cybersecurity is strictly opt-in, directly above its options, and status sits above the grid
        self.assertIn('name="bmMode" value="quick" checked', html)
        self.assertIn('name="bmMode" value="cyber"', html)
        self.assertNotIn('name="bmMode" value="cyber" checked', html)
        self.assertIn('id="bmCyberBox" class="hidden"', html)
        self.assertIn('id="bmCyberPanel"', html)
        self.assertIn('id="bmSizesLabel"', html)
        self.assertLess(html.index('id="bmStatus"'), html.index('class="bm-grid"'))
        self.assertLess(html.index('value="full"'), html.index('value="cyber"'))
        self.assertLess(html.index('value="cyber"'), html.index('id="bmCyberBox"'))

    def test_worker_crash_and_transport_errors_abort_and_do_not_inflate_scores(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = Config(config_path=str(Path(root) / "station.json"))
            cache = Path(root) / "cyber-datasets"
            datasets, suites = _make_fixtures(cache)

            # 1) Worker death after question 1 aborts immediately instead of looping all tasks
            worker = SimpleNamespace(
                config=cfg, api_model_id="cyber-m", engine="basalt",
                engine_label="Basalt 0.10.0", state="running", plan={"context": 16384, "slots": 1},
            )
            calls = []

            def crash_after_first(_w, _c, _m, **_k):
                calls.append(1)
                if len(calls) == 1:
                    worker.state = "error"
                    return {"content": "ANSWER: A"}
                raise AssertionError("Should have aborted before sending task 2")

            with patch.object(cb, "DATASETS", datasets), patch.object(cb, "SUITES", suites), \
                    patch.object(b, "request", side_effect=crash_after_first):
                with self.assertRaisesRegex(RuntimeError, "Worker stopped"):
                    cb.run(worker, threading.Event(), cfg, ["cyber_quick"])
            self.assertEqual(len(calls), 1)

            # 2) Three consecutive transport errors abort instead of looping through remaining tasks
            worker.state = "running"
            calls.clear()

            def transport_fail(_w, _c, _m, **_k):
                calls.append(1)
                if len(calls) == 1:
                    return {"content": "ANSWER: A"}
                raise TimeoutError("timed out")

            with patch.object(cb, "DATASETS", datasets), patch.object(cb, "SUITES", suites), \
                    patch.object(b, "request", side_effect=transport_fail):
                with self.assertRaisesRegex(RuntimeError, "unreachable"):
                    cb.run(worker, threading.Event(), cfg, ["cyber_quick"])
            self.assertEqual(len(calls), 4)

            # 3) Partial Inconclusive run excludes inconclusive items from valid_rate and omits inflated overall
            calls.clear()

            def mostly_inconclusive(_w, _c, _m, **_k):
                calls.append(1)
                if len(calls) == 1:
                    return {"content": "ANSWER: A"}
                raise b.Inconclusive("Incomplete response")

            with patch.object(cb, "DATASETS", datasets), patch.object(cb, "SUITES", suites), \
                    patch.object(b, "request", side_effect=mostly_inconclusive):
                result = cb.run(worker, threading.Event(), cfg, ["cyber_quick"])
            self.assertEqual(result["scored"], 1)
            self.assertEqual(result["total"], 6)
            self.assertEqual(result["invalid"], 5)
            self.assertEqual(result["valid_rate"], round(100.0 * 1 / 6, 2))
            self.assertIsNone(result["overall"])
            self.assertIsNone(result["rating"])
            self.assertIsNone(result["suites"]["cybermetric_80"]["score"])
            self.assertIsNone(result["suites"]["cti_ate"]["score"])

            # 4) Zero scored tasks raises Inconclusive instead of returning an empty run
            with patch.object(cb, "DATASETS", datasets), patch.object(cb, "SUITES", suites), \
                    patch.object(b, "request", side_effect=b.Inconclusive("Incomplete response")):
                with self.assertRaises(b.Inconclusive):
                    cb.run(worker, threading.Event(), cfg, ["cyber_quick"])


if __name__ == "__main__":
    unittest.main()
