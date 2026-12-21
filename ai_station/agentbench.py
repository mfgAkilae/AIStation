"""Small, deterministic agent tasks. No generated code or tool is executed."""

import ast
import json
import tempfile
import time
from pathlib import Path


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def project(root, ask):
    source = "def clamp(x):\n    return min(0, max(9, x))\n"
    file = root / "limits.py"
    file.write_text(source, encoding="utf-8")
    reply = ask("Repair limits.py to clamp integers to the inclusive interval 0..9. "
                'Return {"line":2,"replacement":"..."} with the entire indented replacement line.\n' + source)
    if not isinstance(reply, dict) or set(reply) != {"line", "replacement"} or not same(reply["line"], 2):
        return False
    line = reply["replacement"]
    if not isinstance(line, str) or not line.startswith("    ") or "\n" in line or "\r" in line:
        return False
    file.write_text(source.splitlines(True)[0] + line, encoding="utf-8")
    # Accept only the tiny min/max expression language. No eval, imports or attribute access.
    if len(line) > 160:
        return False
    try:
        tree = ast.parse(file.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    body = tree.body[0].body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False

    def value(node, x):
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min")
                and len(node.args) == 2 and not node.keywords):
            op = min if node.func.id == "min" else max
            return op(value(node.args[0], x), value(node.args[1], x))
        raise ValueError("Unsupported expression")

    return all(value(body[0].value, x) == min(9, max(0, x)) for x in range(-12, 21))


def tests(root, ask):
    rows = ask("Write exactly three unit test vectors for clamp(x) to integer range 0..9: "
               "one below the lower bound, one strictly inside, one above the upper bound. "
               'Return {"cases":[[input,expected],...]} with integer values.')
    pairs = rows["cases"]
    if not isinstance(pairs, list) or len(pairs) != 3:
        return False
    domains = set()
    for x, y in pairs:
        if type(x) is not int or type(y) is not int or y != max(0, min(9, x)):
            return False
        domains.add("below" if x < 0 else "above" if x > 9 else "middle" if 0 < x < 9 else "")
    return domains == {"below", "above", "middle"}


def rename(root, ask):
    files = {"api.py": "def total(xs): return sum(xs)", "ui.py": "from api import total\nvalue = total([3])",
             "notes.txt": "total"}
    for path, body in files.items():
        (root / path).write_text(body, encoding="utf-8")
    changes = ask("Rename the Python symbol total to subtotal across this project. Preserve all formatting. "
                  "Leave notes unchanged. Return a JSON object mapping only changed filenames to complete contents.\n"
                  + json.dumps(files))
    if not isinstance(changes, dict) or set(changes) != {"api.py", "ui.py"}:
        return False
    for name in ("api.py", "ui.py"):
        (root / name).write_text(changes[name], encoding="utf-8")
    return all((root / k).read_text(encoding="utf-8") == (v.replace("total", "subtotal") if k.endswith(".py") else v)
               for k, v in files.items())


def review(root, ask):
    return same(ask('Review this function for a mutable default bug. Return {"line":number,"second":[...]} '
                    'where second is the result of the second call.\n'
                    '1 def add(x, items=[]):\n2     items.append(x)\n3     return items\n4 add(4)\n5 add(7)'),
                {"line": 1, "second": [4, 7]})


def memory(root, ask):
    messages = [{"role": "user", "content": "Project code is RIVER-57. Never change it."},
                {"role": "assistant", "content": "Understood."}]
    for i in range(12):
        messages.extend([{"role": "user", "content": "Append this unrelated inventory:\n" +
                          "\n".join(f"task-{i}-{j} closed" for j in range(48))},
                         {"role": "assistant", "content": "Added."}])
    return same(ask('Return {"code":"...","closed":number} for the original project code and total closed tasks.',
                    messages), {"code": "RIVER-57", "closed": 576})


def chain(root, ask):
    messages = [{"role": "user", "content": "Use find to look up orchard, then inspect its result by id."}]
    for name, key, value, result in (("find", "name", "orchard", {"id": "p-731"}),
                                     ("inspect", "id", "p-731", {"state": "ready"})):
        tool = dict(type="function", function=dict(name=name, parameters=dict(type="object",
                    properties={key: {"type": "string"}}, required=[key])))
        reply = ask(None, messages, [tool])
        calls = reply.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] != name:
            return False
        if not same(json.loads(calls[0]["function"]["arguments"]), {key: value}):
            return False
        messages.extend([dict(role="assistant", content="", tool_calls=calls),
                         dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(result))])
    return same(ask('Return only {"state":"..."} for this project.', messages), {"state": "ready"})


TASKS = {"repair": project, "tests": tests, "multi_file": rename, "review": review, "tools": chain, "history": memory}


def run(worker, cancel, progress=lambda name: None):
    from . import benchmark as b

    def ask(prompt, history=(), tools=None):
        messages = list(history)
        if prompt:
            messages.append(b.user(prompt + "\nReturn valid JSON only, without markdown."))
        reply = b.request(worker, cancel, messages, max_tokens=1536, **({"tools": tools} if tools else {}))
        return reply if tools else json.loads(reply["content"])

    results = {}
    for key, task in TASKS.items():
        if cancel.is_set():
            raise b.Cancelled
        progress(key)
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="station-agent-") as directory:
                passed = task(Path(directory), ask)
        except (b.Inconclusive, OSError, b.http.client.HTTPException):
            passed = None
        except (KeyError, TypeError, IndexError, ValueError, RecursionError, OverflowError):
            passed = False
        results[key] = dict(passed=passed, seconds=round(time.monotonic()-started, 3))
    return dict(version=1, tasks=results)


def rating(agent):
    tasks = (agent or {}).get("tasks", {})
    scored = [v for v in tasks.values() if v["passed"] is not None]
    passed = sum(v["passed"] for v in scored)
    label = ("Untested" if len(scored) < 4 else "Recommended" if passed >= 5 and
             tasks.get("tools", {}).get("passed") and tasks.get("repair", {}).get("passed")
             else "Limited" if passed >= 3 else "Unsuitable")
    return dict(label=label, passed=passed, scored=len(scored),
                seconds=round(sum(v["seconds"] for v in tasks.values())/passed, 2) if passed else None)
