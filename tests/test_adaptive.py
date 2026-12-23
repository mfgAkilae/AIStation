import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from ai_station import adaptive, agentbench, benchmark, peers, routing
from tools.import_localbench import choose, collect


class AdaptiveTests(unittest.TestCase):
    def test_synthetic_project_and_closed_expression_language(self):
        with tempfile.TemporaryDirectory() as root:
            for expr, ok in [("min(9, max(x, 0))", True), ("max(0,min(9,x))", True),
                             ("min(0,max(9,x))", False), ("x + 1", False), ("other()", False)]:
                with self.subTest(expr=expr):
                    def answer(prompt, expr=expr):
                        return {"line": 2, "replacement": "    return " + expr}
                    if expr in ("x + 1", "other()"):
                        with self.assertRaises(ValueError):
                            agentbench.project(Path(root), answer)
                    else:
                        self.assertEqual(agentbench.project(Path(root), answer), ok)
            self.assertFalse(agentbench.rename(Path(root), lambda prompt: {"../wrong": "bad"}))
            self.assertFalse(agentbench.tests(Path(root), lambda prompt: {"cases": [[-1, False], [3, 3], [10, 9]]}))

    def test_agent_pipeline_scoring_and_no_output_storage(self):
        def reply(worker, cancel, messages, **opts):
            if opts.get("tools"):
                tool = opts["tools"][0]["function"]["name"]
                args = {"find": {"name": "orchard"}, "inspect": {"id": "p-731"}}[tool]
                if tool == "inspect":
                    self.assertEqual(messages[-1]["role"], "tool")
                return dict(tool_calls=[dict(id="test", function=dict(name=tool, arguments=json.dumps(args)))])
            prompt = messages[-1]["content"]
            if prompt.startswith("Repair"):
                return dict(content='{"line":2,"replacement":"    return min(9, max(x, 0))"}')
            if prompt.startswith("Write"):
                return dict(content='{"cases":[[-2,0],[4,4],[12,9]]}')
            if prompt.startswith("Rename"):
                return dict(content=json.dumps({"api.py": "def subtotal(xs): return sum(xs)",
                                                 "ui.py": "from api import subtotal\nvalue = subtotal([3])"}))
            if prompt.startswith("Review"):
                return dict(content='{"line":1,"second":[4,7]}')
            if "original project code" in prompt:
                self.assertGreater(len(messages), 20)
                return dict(content='{"code":"RIVER-57","closed":576}')
            return dict(content='{"state":"ready"}')

        stop = threading.Event()
        with patch.object(benchmark, "request", side_effect=reply):
            agent = agentbench.run(None, stop)
        self.assertEqual(agentbench.rating(agent)["label"], "Recommended")
        self.assertEqual(agentbench.rating(agent)["passed"], 6)
        self.assertNotIn("orchard", json.dumps(agent))
        with patch.object(benchmark, "request", side_effect=benchmark.Inconclusive()):
            self.assertEqual(agentbench.rating(agentbench.run(None, stop))["label"], "Untested")
        stop.set()
        with self.assertRaises(benchmark.Cancelled):
            agentbench.run(None, stop)

    def test_role_evidence_and_outcomes_are_separate(self):
        def role(prompt):
            return routing.workload(dict(model="station/auto", messages=[dict(content=prompt)])).role
        self.assertEqual(role("Review this change"), "review")
        self.assertEqual(role("Find the entry point"), "research")
        self.assertEqual(role("debug this regression"), "debug")
        self.assertEqual(role("Rename foo"), "edit")
        self.assertEqual(role("Delegate this"), "orchestrate")
        demand = adaptive.Demand()
        demand.outcomes.extend([("a", "debug", False)] * 4)
        self.assertGreater(demand.factor("a", "debug"), demand.factor("a", "review"))
        reasons = []
        self.assertLess(adaptive.adjust(10, "review", {"rates": {"Code": 95}}, None, reasons), 10)
        self.assertIn("LocalBench", reasons[0])
        prior = {"tasks": {"review": {"passed": True, "seconds": 900}}}
        self.assertEqual(adaptive.adjust(10, "review", None, prior, [], same_setup=False), 5)
        self.assertEqual(adaptive.adjust(10, "vision", {"rates": {"Code": 95}}, None, []), 10)

    def test_slot_window_and_cooldown(self):
        demand = adaptive.Demand()
        with patch.object(adaptive.time, "monotonic", return_value=100):
            demand.observe("a", 3, 8100)
            demand.observe("a", 4, 8500)
        self.assertEqual(demand.shape("a", 2, 101), (2, 16384))
        self.assertEqual(demand.shape("a", 8, 101), (4, 16384))
        self.assertEqual(demand.shape("a", 8, 701), (1, 0))

    def test_import_only_rescored_complete_local_runs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            run = dict(version="2.1", alias="model", state="complete", slot=dict(model="model"),
                       finished="2026-01-01", answer="private")
            for i, patch_ in enumerate([{}, {"state": "failed"}, {"external": True}, {"alias": "wrong"}]):
                (path / f"{i}.json").write_text(json.dumps({**run, **patch_}), encoding="utf-8")
            def score(row):
                self.assertEqual(row, run)
                return dict(eligible=True, score=56.2, rates={"Code": 72, "Prose": 80})
            result = collect(path, score)
            self.assertEqual(result["model"]["rates"], {"Code": 72})
            self.assertNotIn("private", json.dumps(result))

    def test_probe_selection_skips_tasks_everyone_fails_or_solves(self):
        from types import SimpleNamespace as Task
        tasks = [Task(id=i, category=c, expected=[1, 2, 3, 4]) for i, c in
                 [("hard", "Logic"), ("easy", "Code"), ("good", "Code"), ("slow", "State"), ("cut", "Data"), ("de", "Deutsch")]]
        points = dict(hard=0, easy=4, good=3, slow=3, cut=3, de=3)
        run = {t.id: dict(points=points[t.id], finish="length" if t.id == "cut" else "stop",
                          tokens=20000 if t.id == "slow" else 1200) for t in tasks}
        self.assertEqual([t.id for t in choose(tasks, [run, run])], ["good"])

    def test_peers_require_explicit_origins_and_concrete_models(self):
        config = dict(origin="https://host.example", model="model", name="lab")
        for change in ({"model": "station/auto"}, {"origin": "http://host.example"},
                       {"origin": "https://user@host.example"}, {"overflow": ["station/vision"]},
                       {"key_env": "OTHER"}, {"slots": True}, {"origin": "https://host.example/path"}):
            with self.assertRaises(ValueError):
                peers.parse([{**config, **change}], routing.ALIASES)
        host = peers.parse([config], routing.ALIASES)["station/host/lab"]
        self.assertFalse(host.aliases)
        self.assertNotIn("origin", host.snapshot())
