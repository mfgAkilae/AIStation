"""Local, bounded evidence for model selection and demand-based worker sizing."""

from collections import defaultdict, deque
import json
import re
import time

from . import agentbench


def localbench(config):
    try:
        data = json.loads(config.save_path().with_suffix(".localbench.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != "2.1":
            return {}
        return {name: row for name, row in data.get("models", {}).items()
                if isinstance(row, dict) and isinstance(row.get("rates"), dict)
                and all(type(v) in (float, int) and 0 <= v <= 100 for v in [row.get("core"), *row["rates"].values()])}
    except (OSError, ValueError, KeyError, AttributeError, RecursionError):
        return {}


def localbench_cyber(config):
    try:
        data = json.loads(config.save_path().with_suffix(".localbench.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("cyber"), dict):
            return {}
        out = {}
        for name, row in data["cyber"].items():
            if (isinstance(row, dict) and isinstance(row.get("suites"), dict)
                    and isinstance(row.get("suite_ids"), list)
                    and type(row.get("overall")) in (float, int) and 0 <= row["overall"] <= 100):
                out[name] = row
        return out
    except (OSError, ValueError, KeyError, AttributeError, RecursionError):
        return {}


def role(kind, text):
    if kind == "vision":
        return kind
    for name, pattern in (
        ("review", r"\b(review|reviewe|codeprüfung)\b"),
        ("debug", r"\b(debug|diagnose|root cause|analysiere|fehlerursache|regression)\b"),
        ("research", r"\b(locate|find|search|where|suche|finde|recherchiere)\b"),
        ("orchestrate", r"\b(orchestrate|delegate|coordinate|delegiere|koordiniere)\b"),
        ("edit", r"\b(rename|typo|umbenennen|tippfehler)\b")):
        if re.search(pattern, text, re.I):
            return name
    return kind


SIGNALS = {
    "coding": (("Code",), ("repair", "tests", "multi_file")),
    "edit": (("Code",), ("multi_file",)), "review": (("Code", "Logic"), ("review", "tests")),
    "debug": (("Logic", "Code"), ("repair", "review")),
    "reasoning": (("Math", "Logic"), ("review",)),
    "research": (("Reading", "State"), ("history", "tools")),
    "orchestrate": (("Planning", "Routing"), ("tools", "history")),
    "subagent": (("Routing", "Code"), ("tools", "multi_file")),
}


def adjust(seconds, role, challenge, agent, reasons, *, same_setup=True):
    categories, probes = SIGNALS.get(role, ((), ()))
    rates = (challenge or {}).get("rates", {})
    scores = [rates[k] for k in categories if k in rates]
    if scores:
        score = sum(scores)/len(scores)
        reasons.append(f"LocalBench {role} {score:.0f}%")
        seconds *= 1.5 - score/100
    if not agent or not probes:
        return seconds
    rating = agentbench.rating(agent)
    results = [agent["tasks"][p]["passed"] for p in probes if p in agent["tasks"]
               and agent["tasks"][p]["passed"] is not None]
    if results:
        reasons.append(f"Agent {role} {sum(results)}/{len(results)}")
        seconds *= 1.5 - sum(results)/len(results)
    if same_setup and rating["seconds"] is not None:
        reasons.append(f"{rating['seconds']} s per successful task")
        seconds += min(30, rating["seconds"] * .15)
    return seconds


class Demand:
    """All calls are made while holding the pool condition."""

    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=32))
        self.changed = {}
        self.running = {}
        self.outcomes = deque(maxlen=200)

    def observe(self, name, concurrency, context):
        self.samples[name].append((time.monotonic(), concurrency, context))

    def shape(self, name, limit, now=None):
        now = time.monotonic() if now is None else now
        recent = [r for r in self.samples.get(name, ()) if now - r[0] < 600]
        peak = max((r[1] for r in recent), default=1)
        slots = min(limit, 4 if peak >= 4 else 2 if peak >= 2 else 1)
        context = max((r[2] for r in recent), default=0)
        return slots, max(8192, 1 << (context - 1).bit_length()) if slots > 1 else 0

    def retention(self, name):
        return 30 * sum(time.monotonic() - row[0] < 600 for row in self.samples.get(name, ()))

    def factor(self, name, role):
        matching = [r for r in self.outcomes if r[:2] == (name, role)]
        if len(matching) < 3:
            return 1
        # HTTP completion is an availability signal, never proof of task quality.
        return 1 + sum(not r[2] for r in matching)/len(matching)
