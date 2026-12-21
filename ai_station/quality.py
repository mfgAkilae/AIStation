"""Versioned, deterministic probes. Never execute generated code or call a tool."""
from __future__ import annotations

import json

from . import benchmark_checks

VERSION = 1

# Group, case ID, input, expected value. All prompts are synthetic.
CASES = (
    ("coding", "slice", "Trace Python: print(list(range(10))[8:1:-3])", [8, 5, 2]),
    ("coding", "alias", "Trace Python: x = [2]; y = [x, x]; y[0].append(5); print(y)", [[2, 5], [2, 5]]),
    ("coding", "closure", "Trace Python: fs = [lambda: i for i in range(3)]; print([f() for f in fs])", [2, 2, 2]),
    ("coding", "reduce", "Trace JavaScript: [1,2,3,4].reduce((x,y) => 2*x + y, 0)", 26),
    ("reasoning", "schedule", "A takes 4 minutes. After A, B and C run in parallel for 7 and 9 minutes. "
     "D starts after both and takes 2 minutes. Find the minimum elapsed minutes.", 15),
    ("reasoning", "remainder", "Find the smallest positive integer with remainder 2 modulo 5 and 3 modulo 7.", 17),
    ("reasoning", "count", "Of 80 people, 42 speak French, 30 Italian and 12 both. How many speak neither?", 20),
    ("reasoning", "distance", "Walk 3 units east, then 12 north, then 8 west. "
     "Find the straight-line distance from the start.", 13),
    ("json", "filter", "Keep only values above 2 from [1,3,2,5]. "
     "Use an object with keys values (array) and count (integer).", {"values": [3, 5], "count": 2}),
    ("json", "types", "Return an object with enabled as false, retries as zero and owner as null.",
     {"enabled": False, "retries": 0, "owner": None}),
    ("tools", "selection", "Call the weather tool with city set to exactly Vienna.", ("weather", {"city": "Vienna"})),
    ("tools", "arguments", "Call the inventory tool for SKU A19 and quantity 3.", ("inventory", {"sku": "A19", "quantity": 3})),
)


def _tool(name, **fields):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in fields.items()},
        "required": list(fields), "additionalProperties": False}}}


TOOLS = [_tool("weather", city="string"), _tool("inventory", sku="string", quantity="integer")]


def same(value, expected):
    # JSON's booleans and integers compare equal in Python. Require exact types.
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def grade(group, msg, expected):
    if group == "tools":
        name, args = expected
        return benchmark_checks.tool_call(msg, name, args)
    text = msg.get("content") or ""
    if group == "json":
        return same(benchmark_checks.decode(text), expected)
    # Code and logic probes grade the value, including single-value wrappers.
    value = benchmark_checks.decode(benchmark_checks.unfence(text))
    if isinstance(value, dict) and len(value) == 1:
        value = next(iter(value.values()))
    return same(value, expected)


def run(worker, cancel):
    from . import benchmark as bench
    results = {}
    for group, key, prompt, expected in CASES:
        if cancel.is_set():
            raise bench.Cancelled
        options = {}
        if group == "tools":
            options["tools"] = TOOLS
        else:
            prompt += " Return only the result as one JSON value, without explanation."
            if type(expected) is int:
                prompt += " Return a bare integer."
            if group == "json":
                options["response_format"] = {"type": "json_object"}
        try:
            msg = bench.request(worker, cancel, [bench.user(prompt)], max_tokens=1024, **options)
            passed = grade(group, msg, expected)
        except bench.ERRORS:
            passed = None
        results.setdefault(group, {})[key] = passed
    return {"version": VERSION, "groups": results}


def score(row, group):
    suite = (row or {}).get("quality") or {}
    if suite.get("version") != VERSION:
        return None
    tests = suite["groups"].get(group, {})
    values = [v for v in tests.values() if v is not None]
    if len(values) < 2:
        return None
    return sum(values) / len(values)


def overall(row):
    """Share of all scored cases, or None when the suite did not run far enough."""
    suite = (row or {}).get("quality") or {}
    if suite.get("version") != VERSION:
        return None
    values = [v for group in suite["groups"].values() for v in group.values() if v is not None]
    return sum(values) / len(values) if len(values) >= 6 else None
