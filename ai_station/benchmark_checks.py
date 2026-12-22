"""Grade synthetic benchmark answers without recording model output."""

import json
import re

FAILURE = {
    "reasoning": "Incorrect or ambiguous book order",
    "coding": "Incorrect or ambiguous output list",
    "multi_turn": "Incorrect or ambiguous recalled number",
    "tools": "Expected one lookup call with integer ID 17",
    "json": "Expected a JSON object with only ok set to true",
}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def decode(value):
    try:
        return json.loads(value, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        return None


def tool_call(msg, name, expected):
    calls = msg.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return False
    call = calls[0]
    func = call.get("function")
    if call.get("type", "function") != "function" or not isinstance(func, dict) or func.get("name") != name:
        return False
    args = func.get("arguments")
    if isinstance(args, str):
        args = decode(args)
    return (isinstance(args, dict) and args == expected
            and all(type(args[key]) is type(value) for key, value in expected.items()))


# Match a complete answer line, never an arbitrary substring in an explanation.
_LABEL = r"(?:(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|order|sequence|output|result|number|key|solution)(?:\s+is)?\s*[:=]?\s*)?"
_ORDER = r"(?<!\w)[A-D](?:[\s,→>-]*[A-D]){3}(?!\w)"
_NUMBER = r"(?<!\w)\d+(?!\w)"
_LIST = r"\[[^\[\]]*\]"


def unfence(text):
    text = re.sub(r"(?m)^[ \t]*(?:~~~|\x60{3})(?:json|python)?[ \t]*$", "", text, flags=re.I).strip()
    inline = re.fullmatch(r"\x60([^\x60]+)\x60", text)
    return inline[1].strip() if inline else text


def _answer_line(text, pattern):
    text = unfence(text)
    candidates = []
    for line in text.splitlines():
        # Strip wrappers at the edges only, retaining the contents of lists.
        line = line.strip(" \t*\x60_\"'.!✓✅")
        match = re.fullmatch(_LABEL + r"[*\x60_\"' ]*(" + pattern + r")", line, re.I)
        if match:
            candidates.append(match[1])
    return candidates


def _code_list(value):
    return value == [0, 15, 12] and all(type(item) is int for item in value)


def correct(name, msg):
    """JSON and tools test machine-readable contracts. Other probes test the value."""
    if name == "tools":
        return tool_call(msg, "lookup", {"id": 17})
    text = msg.get("content")
    if not isinstance(text, str) or not text.strip():
        return False
    if name == "json":
        obj = decode(text)
        return isinstance(obj, dict) and set(obj) == {"ok"} and obj["ok"] is True
    if name == "coding":
        # A wrapped result may span several lines. Reject competing answers.
        arrays = re.findall(_LIST, text)
        if not arrays or not all(_code_list(decode(item)) for item in arrays):
            return False
        return bool(_answer_line(re.sub(_LIST, "[result]", text), _LIST))
    if name == "reasoning":
        values = {re.sub("[^A-D]", "", item.upper()) for item in re.findall(_ORDER, text, re.I)}
        return values == {"DCAB"} and bool(_answer_line(text, _ORDER))
    if name == "multi_turn":
        return set(re.findall(_NUMBER, text)) == {"7319"} and bool(_answer_line(text, _NUMBER))
    raise ValueError("Unknown check")


def recalled(text):
    """The stream prompt asks for the key first, followed by a count."""
    line = unfence(text).lstrip(" \t*\x60_\"'")
    return bool(re.match(_LABEL + r"[*\x60_\"']*ORBIT(?!\w)[*\x60_\"']*(?:[ \t]*[.,:;!\-–—]?[ \t]*(?:$|\n|1\b))", line, re.I))
