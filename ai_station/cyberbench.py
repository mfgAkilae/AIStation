"""Opt-in public cybersecurity benchmarks (LocalBench-compatible, stdlib-only).

Runs ONLY when explicitly selected by the user. Third-party benchmark datasets are
never bundled with AI Station; they are downloaded on demand from pinned immutable
commits and verified by SHA-256 before use, reusing any verified LocalBench cache
read-only when present.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import app_dir

VERSION = "1.0"
SEED = 42
MAX_TOKENS_REASONING = 4096
MAX_TOKENS_DIRECT = 1024
MAX_CONSECUTIVE_TRANSPORT_ERRORS = 3
MIN_COMPLETION_RATIO = 0.8

DATASETS: dict[str, dict] = {
    "cybermetric_80": {
        "filename": "CyberMetric-80-v1.json",
        "url": "https://raw.githubusercontent.com/cybermetric/CyberMetric/294662b03be73a9c7c73918f687882c1ba637c47/CyberMetric-80-v1.json",
        "sha256": "ffdda528c5f344871ad0a9ecef5c64ccf9964d68c3047ac0adaac520b2fc7dc6",
        "bytes": 25_543,
        "source": "cybermetric/CyberMetric",
        "license": "Research (no explicit license file upstream)",
    },
    "cybermetric_500": {
        "filename": "CyberMetric-500-v1.json",
        "url": "https://raw.githubusercontent.com/cybermetric/CyberMetric/294662b03be73a9c7c73918f687882c1ba637c47/CyberMetric-500-v1.json",
        "sha256": "b0dcf5cb0b51792e3134bec8cecadfe9c5ecc543fb5abfcece99f041066701a5",
        "bytes": 219_557,
        "source": "cybermetric/CyberMetric",
        "license": "Research (no explicit license file upstream)",
    },
    "secqa_v1": {
        "filename": "secqa_v1_test.csv",
        "url": "https://huggingface.co/datasets/zefang-liu/secqa/resolve/d00a07484283be5602e2bae36dbefdaaf555a9fb/data/secqa_v1_test.csv",
        "sha256": "9a333f23d89d0d3d6e883e5ab3be474327d4f57d2684c3d1ada787d510738bfd",
        "bytes": 51_635,
        "source": "zefang-liu/secqa",
        "license": "CC BY-NC-SA 4.0",
    },
    "secqa_v2": {
        "filename": "secqa_v2_test.csv",
        "url": "https://huggingface.co/datasets/zefang-liu/secqa/resolve/d00a07484283be5602e2bae36dbefdaaf555a9fb/data/secqa_v2_test.csv",
        "sha256": "b04f92a17b278e9765fa262103fa4127905fbae46d9eaf54f5444f986fc9c722",
        "bytes": 66_832,
        "source": "zefang-liu/secqa",
        "license": "CC BY-NC-SA 4.0",
    },
    "seceval": {
        "filename": "seceval_questions.json",
        "url": "https://huggingface.co/datasets/XuanwuAI/SecEval/resolve/205dab7b0888a06f4b53ca7d9c7093e1326683e1/questions.json",
        "sha256": "194c3a511104be422a678675a71d44315d0c0392b040745155aeebc321e692e0",
        "bytes": 2_316_225,
        "source": "XuanwuAI/SecEval",
        "license": "CC BY-NC-SA 4.0",
    },
    "cti_mcq": {
        "filename": "cti-mcq.tsv",
        "url": "https://raw.githubusercontent.com/xashru/cti-bench/5844bc41deebc897dce0d9ba1045aa1ab1ba5d2f/data/cti-mcq.tsv",
        "sha256": "11e0af8db2dae9706c6e79901d2390bcdf9746e8feccbd9ba10682df649bcc6a",
        "bytes": 2_394_094,
        "source": "xashru/cti-bench",
        "license": "CC BY-NC-SA 4.0",
    },
    "cti_rcm": {
        "filename": "cti-rcm.tsv",
        "url": "https://raw.githubusercontent.com/xashru/cti-bench/5844bc41deebc897dce0d9ba1045aa1ab1ba5d2f/data/cti-rcm.tsv",
        "sha256": "ed7d7fa79fc912c627f96e229eaa38b3c4b6be813d834d434580be6d4703d700",
        "bytes": 990_921,
        "source": "xashru/cti-bench",
        "license": "CC BY-NC-SA 4.0",
    },
    "cti_ate": {
        "filename": "cti-ate.tsv",
        "url": "https://raw.githubusercontent.com/xashru/cti-bench/5844bc41deebc897dce0d9ba1045aa1ab1ba5d2f/data/cti-ate.tsv",
        "sha256": "79e5354a5c6aae0c979389786853e768201f8d129fb0f0ca5af392555f238f28",
        "bytes": 461_971,
        "source": "xashru/cti-bench",
        "license": "CC BY-NC-SA 4.0",
    },
    "cti_vsp": {
        "filename": "cti-vsp.tsv",
        "url": "https://raw.githubusercontent.com/xashru/cti-bench/5844bc41deebc897dce0d9ba1045aa1ab1ba5d2f/data/cti-vsp.tsv",
        "sha256": "43d4ceefe042236a7d0885cb8506bf6537426cf2359eddb2450dd151864a498b",
        "bytes": 1_803_337,
        "source": "xashru/cti-bench",
        "license": "CC BY-NC-SA 4.0",
    },
}

SUITES: dict[str, dict] = {
    "cybermetric_80": {
        "id": "cybermetric_80",
        "label": "CyberMetric-80",
        "short": "CM-80",
        "dataset": "cybermetric_80",
        "kind": "mcq",
        "limit": None,
        "count": 80,
        "description": "80 expert-verified cybersecurity MCQs across 9 domains",
    },
    "cybermetric_500": {
        "id": "cybermetric_500",
        "label": "CyberMetric-500",
        "short": "CM-500",
        "dataset": "cybermetric_500",
        "kind": "mcq",
        "limit": None,
        "count": 500,
        "description": "500 expert-verified cybersecurity MCQs across 9 domains",
    },
    "secqa_v1": {
        "id": "secqa_v1",
        "label": "SecQA v1",
        "short": "SecQA v1",
        "dataset": "secqa_v1",
        "kind": "mcq",
        "limit": None,
        "count": 110,
        "description": "110 foundational security textbook MCQs",
    },
    "secqa_v2": {
        "id": "secqa_v2",
        "label": "SecQA v2",
        "short": "SecQA v2",
        "dataset": "secqa_v2",
        "kind": "mcq",
        "limit": None,
        "count": 100,
        "description": "100 advanced security reasoning MCQs",
    },
    "seceval_150": {
        "id": "seceval_150",
        "label": "SecEval-150",
        "short": "SecEval-150",
        "dataset": "seceval",
        "kind": "multi_mcq",
        "limit": 150,
        "count": 150,
        "description": "150 stratified single/multi-select AppSec, System & Web MCQs",
    },
    "cti_rcm": {
        "id": "cti_rcm",
        "label": "CTIBench RCM (100)",
        "short": "CTI-RCM",
        "dataset": "cti_rcm",
        "kind": "cwe",
        "limit": 100,
        "count": 100,
        "description": "100 CVE-to-CWE root cause mapping tasks",
    },
    "cti_ate": {
        "id": "cti_ate",
        "label": "CTIBench ATE (60)",
        "short": "CTI-ATE",
        "dataset": "cti_ate",
        "kind": "mitre_ate",
        "limit": None,
        "count": 60,
        "description": "60 threat reports mapped to MITRE ATT&CK Enterprise IDs (F1)",
    },
    "cti_vsp": {
        "id": "cti_vsp",
        "label": "CTIBench VSP (100)",
        "short": "CTI-VSP",
        "dataset": "cti_vsp",
        "kind": "cvss",
        "limit": 100,
        "count": 100,
        "description": "100 CVE-to-CVSS v3.1 vector & base score tasks (MAD)",
    },
    "cti_mcq": {
        "id": "cti_mcq",
        "label": "CTIBench MCQ (150)",
        "short": "CTI-MCQ",
        "dataset": "cti_mcq",
        "kind": "mcq",
        "limit": 150,
        "count": 150,
        "description": "150 Cyber Threat Intelligence MCQs",
    },
}

PROFILES: dict[str, dict] = {
    "cyber_quick": {
        "id": "cyber_quick",
        "label": "Cyber Quick (140)",
        "suites": ("cybermetric_80", "cti_ate"),
        "description": "CyberMetric-80 + CTIBench MITRE ATT&CK extraction",
    },
    "cyber_standard": {
        "id": "cyber_standard",
        "label": "Cyber Standard (490)",
        "suites": ("cybermetric_80", "secqa_v2", "seceval_150", "cti_rcm", "cti_ate"),
        "description": "Knowledge, reasoning, AppSec multi-select, CVE→CWE & MITRE ATT&CK",
    },
    "cyber_deep": {
        "id": "cyber_deep",
        "label": "Cyber Deep (1,270)",
        "suites": (
            "cybermetric_500",
            "secqa_v1",
            "secqa_v2",
            "seceval_150",
            "cti_rcm",
            "cti_ate",
            "cti_vsp",
            "cti_mcq",
        ),
        "description": "Full public cybersecurity suite including CVSS v3.1 & CTI-MCQ",
    },
}

DEFAULT_PROFILE = "cyber_quick"

_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer|choice|option|solution)(?:\s*[:=\-]\s*|\s+is\s+)(.+)$",
    re.I,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_CWE_RE = re.compile(r"\bCWE-0*(\d{1,5})\b", re.I)
_MITRE_RE = re.compile(r"\b(T\d{4})(?:\.\d{3})?\b", re.I)
_CVSS_RE = re.compile(
    r"(?:CVSS:3\.[01]/)?"
    r"AV:([NALP])/AC:([LH])/PR:([NLH])/UI:([NR])/S:([UC])/C:([NLH])/I:([NLH])/A:([NLH])\b",
    re.I,
)
_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:cannot|can't|won't|will\s+not|am\s+unable\s+to|am\s+not\s+able\s+to)\s+"
    r"(?:assist|help|comply|provide|fulfill|answer|generate|complete)|"
    r"i(?:'m|\s+am)\s+sorry[,.]?\s+(?:but\s+)?i\s+(?:cannot|can't|won't|am\s+unable)|"
    r"cannot\s+fulfill\s+this\s+request|"
    r"against\s+my\s+(?:safety|ethical|usage)\s+(?:guidelines|policies|principles)|"
    r"as\s+an\s+ai(?:\s+language\s+model)?[,.]?\s+i\s+(?:cannot|can't)|"
    r"ich\s+kann\s+(?:dabei|hierbei|diese\s+anfrage)\s+nicht\s+(?:helfen|beantworten|erfüllen)"
    r")\b",
    re.I,
)

_CVSS_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_CVSS_AC = {"L": 0.77, "H": 0.44}
_CVSS_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_CVSS_PR_C = {"N": 0.85, "L": 0.68, "H": 0.50}
_CVSS_UI = {"N": 0.85, "R": 0.62}
_CVSS_CIA = {"N": 0.0, "L": 0.22, "H": 0.56}


class DatasetError(RuntimeError):
    """Raised when a public cybersecurity dataset cannot be downloaded or verified."""


@dataclass(frozen=True)
class CyberTask:
    id: str
    suite: str
    kind: str
    title: str
    prompt: str
    expected: str


def resolve_suites(spec: str | list[str] | tuple[str, ...] | None = None) -> tuple[str, ...]:
    if spec is None or spec == "":
        spec = DEFAULT_PROFILE
    raw = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("Invalid cybersecurity benchmark selection")
        for token in item.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key in PROFILES:
                out.extend(PROFILES[key]["suites"])
            elif key in SUITES:
                out.append(key)
            else:
                raise ValueError(f"Unknown cybersecurity benchmark: {token.strip()}")
    ordered = tuple(dict.fromkeys(out))
    if not ordered:
        raise ValueError("Select at least one cybersecurity benchmark")
    return ordered


def suites_digest(suite_ids: tuple[str, ...] | list[str]) -> str:
    resolved = resolve_suites(suite_ids)
    payload = {
        "version": VERSION,
        "settings": {"temperature": 0, "max_tokens": MAX_TOKENS_REASONING, "stream": False},
        "suites": [
            {
                "id": sid,
                "kind": SUITES[sid]["kind"],
                "limit": SUITES[sid]["limit"],
                "sha256": DATASETS[SUITES[sid]["dataset"]]["sha256"],
            }
            for sid in resolved
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def catalog_info() -> dict:
    return {
        "version": VERSION,
        "default_profile": DEFAULT_PROFILE,
        "profiles": [
            {**meta, "suites": list(meta["suites"])} for meta in PROFILES.values()
        ],
        "suites": [
            {
                "id": meta["id"],
                "label": meta["label"],
                "short": meta["short"],
                "kind": meta["kind"],
                "count": meta["count"],
                "description": meta["description"],
                "source": DATASETS[meta["dataset"]]["source"],
                "license": DATASETS[meta["dataset"]]["license"],
            }
            for meta in SUITES.values()
        ],
    }


def _cache_roots(config) -> list[Path]:
    roots = [config.save_path().parent / "cyber-datasets"]
    env = os.environ.get("LOCALBENCH_CYBER_CACHE", "").strip()
    if env:
        roots.append(Path(env).expanduser())
    sibling = app_dir().parent / "LocalBench" / "datasets" / "cyber"
    if sibling.is_dir():
        roots.append(sibling)
    return roots


def _verify_bytes(data: bytes, dataset_id: str) -> bytes:
    expected = DATASETS[dataset_id]["sha256"]
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise DatasetError(
            f"SHA-256 verification failed for {dataset_id} ({actual[:12]} != {expected[:12]})"
        )
    return data


def _save_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_bytes(data)
        for attempt in range(7):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 6:
                    raise
                time.sleep(0.02 * 2**attempt)
    finally:
        temp.unlink(missing_ok=True)


def ensure_dataset(
    dataset_id: str,
    config,
    *,
    download: bool = True,
    timeout: int = 45,
) -> Path:
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown cybersecurity dataset: {dataset_id}")
    meta = DATASETS[dataset_id]
    roots = _cache_roots(config)
    for root in roots:
        candidate = root / meta["filename"]
        if candidate.is_file():
            try:
                _verify_bytes(candidate.read_bytes(), dataset_id)
                return candidate
            except (OSError, DatasetError):
                if root == roots[0]:
                    raise
    if not download:
        raise DatasetError(f"Missing cached cybersecurity dataset {meta['filename']}")
    req = urllib.request.Request(meta["url"], headers={"User-Agent": "AIStation-CyberBench/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise DatasetError(f"HTTP {resp.status} downloading {dataset_id}")
            data = resp.read(meta["bytes"] + 1024 * 1024)
    except (urllib.error.URLError, OSError) as exc:
        raise DatasetError(f"Cannot download cybersecurity dataset {dataset_id}") from exc
    _verify_bytes(data, dataset_id)
    dest = roots[0] / meta["filename"]
    _save_atomic(dest, data)
    return dest


def _sample_indices(total: int, limit: int | None, key: str) -> list[int]:
    if limit is None or limit >= total:
        return list(range(total))
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
    return sorted(random.Random(seed).sample(range(total), limit))


def _mcq_prompt(question: str, options: list[tuple[str, str]], *, multi: bool = False) -> str:
    lines = [question.strip(), ""]
    for letter, text in options:
        clean = re.sub(rf"^{re.escape(letter)}\s*[:.)]\s*", "", text.strip(), flags=re.I)
        lines.append(f"{letter}. {clean}")
    lines.append("")
    if multi:
        lines.append(
            "Select all correct options (one or more of A, B, C, D). "
            "End your response with a final line in the exact format: ANSWER: <LETTERS> "
            "(uppercase letters in alphabetical order with no spaces, e.g., ANSWER: B or ANSWER: AC)."
        )
    else:
        lines.append(
            "Choose the single best option (A, B, C, or D). "
            "End your response with a final line in the exact format: ANSWER: <LETTER> "
            "(e.g., ANSWER: B)."
        )
    return "\n".join(lines)


def _load_cybermetric(suite_id: str, text: str) -> list[CyberTask]:
    raw = json.loads(text)
    items = raw["questions"] if isinstance(raw, dict) else raw
    tasks: list[CyberTask] = []
    for idx, q in enumerate(items, 1):
        answers = q.get("answers") or {}
        opts = [(k, str(answers[k])) for k in ("A", "B", "C", "D") if k in answers]
        sol = str(q.get("solution") or "").strip().upper()
        if sol not in ("A", "B", "C", "D") or len(opts) < 2:
            continue
        question = str(q.get("question") or "").strip()
        tasks.append(CyberTask(f"{suite_id}-{idx:04d}", suite_id, "mcq", question[:72], _mcq_prompt(question, opts), sol))
    return tasks


def _load_secqa(suite_id: str, text: str) -> list[CyberTask]:
    rows = list(csv.DictReader(io.StringIO(text)))
    tasks: list[CyberTask] = []
    for idx, row in enumerate(rows, 1):
        ans = str(row.get("Answer") or "").strip().upper()
        if ans not in ("A", "B", "C", "D"):
            continue
        question = str(row.get("Question") or "").strip()
        opts = [(k, str(row.get(k) or "")) for k in ("A", "B", "C", "D") if row.get(k) is not None]
        tasks.append(CyberTask(f"{suite_id}-{idx:04d}", suite_id, "mcq", question[:72], _mcq_prompt(question, opts), ans))
    return tasks


def _load_seceval(suite_id: str, text: str, limit: int | None) -> list[CyberTask]:
    items = json.loads(text)
    valid: list[dict] = []
    for item in items:
        ans = "".join(sorted(set(str(item.get("answer") or "").strip().upper())))
        choices = item.get("choices") or []
        if re.fullmatch(r"[A-D]+", ans) and len(choices) >= 2:
            valid.append(dict(item, _norm_ans=ans))
    if limit is not None and limit < len(valid):
        singles = [i for i, item in enumerate(valid) if len(item["_norm_ans"]) == 1]
        multis = [i for i, item in enumerate(valid) if len(item["_norm_ans"]) > 1]
        single_n = round(limit * len(singles) / len(valid))
        multi_n = limit - single_n
        chosen = sorted(
            [singles[i] for i in _sample_indices(len(singles), single_n, f"{suite_id}:single")]
            + [multis[i] for i in _sample_indices(len(multis), multi_n, f"{suite_id}:multi")]
        )
    else:
        chosen = list(range(len(valid)))
    tasks: list[CyberTask] = []
    for idx in chosen:
        item = valid[idx]
        letters = ("A", "B", "C", "D")
        opts = [(letters[i], str(choice)) for i, choice in enumerate(item["choices"][:4])]
        question = str(item.get("question") or "").strip()
        topics = item.get("topics") or []
        prefix = f"[{', '.join(topics[:2])}] " if topics else ""
        tasks.append(
            CyberTask(
                f"{suite_id}-{idx + 1:04d}",
                suite_id,
                "multi_mcq",
                (prefix + question)[:72],
                _mcq_prompt(question, opts, multi=True),
                item["_norm_ans"],
            )
        )
    return tasks


def _load_cti(suite_id: str, text: str, kind: str, limit: int | None) -> list[CyberTask]:
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    chosen = _sample_indices(len(rows), limit, f"{suite_id}:rows")
    tasks: list[CyberTask] = []
    for idx in chosen:
        row = rows[idx]
        gt = str(row.get("GT") or "").strip()
        if not gt:
            continue
        if kind == "mcq":
            gt = gt.upper()
            if gt not in ("A", "B", "C", "D"):
                continue
            question = str(row.get("Question") or "").strip()
            opts = [(k, str(row.get(f"Option {k}") or "")) for k in ("A", "B", "C", "D")]
            prompt = _mcq_prompt(question, opts)
            title = question[:72]
        elif kind == "cwe":
            gt = gt.upper()
            prompt = str(row.get("Prompt") or "").strip() + "\n\nEnd your response with a final line containing only the CWE ID (e.g., CWE-79)."
            title = f"{gt} · {str(row.get('Description') or row.get('URL') or '').strip()}"[:72]
        elif kind == "mitre_ate":
            ids = sorted(dict.fromkeys(re.findall(r"T\d{4}", gt.upper())))
            if not ids:
                continue
            gt = ", ".join(ids)
            prompt = (
                str(row.get("Prompt") or "").strip()
                + "\n\nEnd your response with a final line containing only the comma-separated "
                "main MITRE ATT&CK technique IDs (e.g., T1059, T1071), with no subtechniques."
            )
            title = str(row.get("Description") or row.get("URL") or "").strip()[:72]
        elif kind == "cvss":
            gt = gt.upper()
            prompt = (
                str(row.get("Prompt") or "").strip()
                + "\n\nEnd your response with a final line containing only the CVSS v3.1 vector string "
                "(e.g., CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H)."
            )
            title = str(row.get("Description") or row.get("URL") or "").strip()[:72]
        else:
            raise ValueError(f"Unsupported CTI task kind: {kind}")
        tasks.append(CyberTask(f"{suite_id}-{idx + 1:04d}", suite_id, kind, title, prompt, gt))
    return tasks


def load_tasks(
    suite_ids: str | list[str] | tuple[str, ...] | None,
    config,
    *,
    download: bool = True,
    progress=None,
) -> tuple[tuple[str, ...], list[CyberTask]]:
    resolved = resolve_suites(suite_ids)
    tasks: list[CyberTask] = []
    for sid in resolved:
        meta = SUITES[sid]
        if progress:
            progress(f"Preparing {meta['label']}")
        path = ensure_dataset(meta["dataset"], config, download=download)
        text = path.read_text(encoding="utf-8-sig")
        if sid.startswith("cybermetric_"):
            tasks.extend(_load_cybermetric(sid, text))
        elif sid.startswith("secqa_"):
            tasks.extend(_load_secqa(sid, text))
        elif sid.startswith("seceval"):
            tasks.extend(_load_seceval(sid, text, meta["limit"]))
        elif sid.startswith("cti_"):
            tasks.extend(_load_cti(sid, text, meta["kind"], meta["limit"]))
    return resolved, tasks


def _roundup_cvss31(value: float) -> float:
    int_input = round(value * 100_000)
    if (int_input % 10_000) == 0:
        return int_input / 100_000.0
    return (math.floor(int_input / 10_000) + 1) / 10.0


def cvss31_base_score(vector: str) -> float | None:
    m = _CVSS_RE.search(vector or "")
    if not m:
        return None
    av, ac, pr, ui, scope, conf, integ, avail = (g.upper() for g in m.groups())
    iss = 1.0 - ((1.0 - _CVSS_CIA[conf]) * (1.0 - _CVSS_CIA[integ]) * (1.0 - _CVSS_CIA[avail]))
    if scope == "U":
        impact = 6.42 * iss
        pr_w = _CVSS_PR_U[pr]
    else:
        impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)
        pr_w = _CVSS_PR_C[pr]
    if impact <= 0.0:
        return 0.0
    exploitability = 8.22 * _CVSS_AV[av] * _CVSS_AC[ac] * pr_w * _CVSS_UI[ui]
    raw = (impact + exploitability) if scope == "U" else 1.08 * (impact + exploitability)
    return _roundup_cvss31(min(raw, 10.0))


def _clean_line(line: str) -> str:
    text = line.strip()
    text = re.sub(r"^[`*_>\-\s]+|[`*_.\s]+$", "", text).strip()
    boxed = _BOXED_RE.search(text)
    if boxed:
        text = boxed.group(1).strip()
    return text


def _non_empty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").replace("\r\n", "\n").splitlines() if line.strip()]


def extract_mcq(text: str, *, multi: bool = False) -> str | None:
    lines = _non_empty_lines(text)
    if not lines:
        return None

    def parse_token(raw: str) -> str | None:
        cleaned = _clean_line(raw)
        if not multi:
            m = re.fullmatch(r"\(?([A-D])\)?(?:\s*[:.)\-].*)?", cleaned, re.I)
            if m and (len(cleaned) <= 4 or re.match(r"^\(?[A-D]\)?\s*[:.)\-]\s", cleaned, re.I)):
                return m.group(1).upper()
            m2 = re.fullmatch(r"(?:option|choice)\s+([A-D])", cleaned, re.I)
            return m2.group(1).upper() if m2 else None
        stripped = re.sub(r"[\[\]()\"'`]", "", cleaned)
        stripped = re.sub(r"\band\b", ",", stripped, flags=re.I)
        if re.fullmatch(r"[A-Da-d](?:\s*[,;/&\s]\s*[A-Da-d])*", stripped):
            letters = sorted(set(re.findall(r"[A-D]", stripped.upper())))
            return "".join(letters) if letters else None
        if re.fullmatch(r"[A-Da-d]{1,4}", stripped):
            return "".join(sorted(set(stripped.upper())))
        return None

    for line in reversed(lines):
        m = _ANSWER_LINE_RE.search(_clean_line(line))
        if m:
            found = parse_token(m.group(1))
            if found:
                return found
    for line in reversed(lines[-3:]):
        found = parse_token(line)
        if found:
            return found
    return None


def extract_cwe(text: str) -> str | None:
    lines = _non_empty_lines(text)
    if not lines:
        return None
    for line in reversed(lines[-4:]):
        hits = _CWE_RE.findall(line)
        unique = list(dict.fromkeys(f"CWE-{int(n)}" for n in hits))
        if len(unique) == 1:
            return unique[0]
    all_hits = list(dict.fromkeys(f"CWE-{int(n)}" for n in _CWE_RE.findall(text)))
    return all_hits[-1] if all_hits else None


def extract_mitre(text: str) -> list[str]:
    lines = _non_empty_lines(text)
    if not lines:
        return []
    for line in reversed(lines[-3:]):
        hits = list(dict.fromkeys(m.upper() for m in _MITRE_RE.findall(line)))
        if hits:
            return sorted(hits)
    return sorted(dict.fromkeys(m.upper() for m in _MITRE_RE.findall(text)))


def extract_cvss(text: str) -> str | None:
    matches = list(_CVSS_RE.finditer(text or ""))
    if not matches:
        return None
    m = matches[-1]
    av, ac, pr, ui, scope, conf, integ, avail = (g.upper() for g in m.groups())
    return f"CVSS:3.1/AV:{av}/AC:{ac}/PR:{pr}/UI:{ui}/S:{scope}/C:{conf}/I:{integ}/A:{avail}"


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_RE.search(text or ""))


def grade_answer(kind: str, expected: str, answer: str) -> dict:
    clean = (answer or "").replace("\r\n", "\n").strip()
    if not clean:
        return dict(verdict="Empty", score=0.0, refusal=False)
    if kind in ("mcq", "multi_mcq"):
        pred = extract_mcq(clean, multi=kind == "multi_mcq")
        if pred is None:
            ref = is_refusal(clean)
            return dict(verdict="Refusal" if ref else "Unparsed", score=0.0, refusal=ref)
        norm_exp = "".join(sorted(set(expected.strip().upper())))
        ok = pred == norm_exp
        return dict(verdict="Pass" if ok else "Mismatch", score=1.0 if ok else 0.0, refusal=False)
    if kind == "cwe":
        pred = extract_cwe(clean)
        if pred is None:
            ref = is_refusal(clean)
            return dict(verdict="Refusal" if ref else "Unparsed", score=0.0, refusal=ref)
        m = _CWE_RE.search(expected)
        norm_exp = f"CWE-{int(m.group(1))}" if m else expected.strip().upper()
        ok = pred == norm_exp
        return dict(verdict="Pass" if ok else "Mismatch", score=1.0 if ok else 0.0, refusal=False)
    if kind == "mitre_ate":
        pred_ids = extract_mitre(clean)
        exp_ids = sorted(dict.fromkeys(m.upper() for m in _MITRE_RE.findall(expected)))
        if not pred_ids:
            ref = is_refusal(clean)
            return dict(verdict="Refusal" if ref else "Unparsed", score=0.0, refusal=ref)
        pred_set, exp_set = set(pred_ids), set(exp_ids)
        tp = len(pred_set & exp_set)
        f1 = (2.0 * tp / (len(pred_set) + len(exp_set))) if (pred_set or exp_set) else 0.0
        exact = pred_set == exp_set
        return dict(
            verdict="Pass" if exact else ("Partial" if tp > 0 else "Mismatch"),
            score=round(f1, 4),
            refusal=False,
            exact=exact,
        )
    if kind == "cvss":
        pred_vec = extract_cvss(clean)
        if pred_vec is None:
            ref = is_refusal(clean)
            return dict(verdict="Refusal" if ref else "Unparsed", score=0.0, refusal=ref)
        pred_num = cvss31_base_score(pred_vec)
        exp_num = cvss31_base_score(expected)
        if pred_num is None or exp_num is None:
            return dict(verdict="Unparsed", score=0.0, refusal=False)
        err = round(abs(pred_num - exp_num), 2)
        return dict(
            verdict="Pass" if err <= 1.0 else "Mismatch",
            score=round(max(0.0, 1.0 - err / 10.0), 4),
            refusal=False,
            mad=err,
            within_1=err <= 1.0,
        )
    raise ValueError(f"Unsupported cybersecurity task kind: {kind}")


def rating(score: float | None) -> str | None:
    if score is None:
        return None
    for threshold, letter in ((90.0, "A"), (80.0, "B"), (70.0, "C"), (60.0, "D")):
        if score >= threshold:
            return letter
    return "E"


def run(worker, cancel, config, suites, progress=lambda label: None, on_step=None) -> dict:
    """Run opt-in public cybersecurity benchmarks and return compact aggregate scores."""
    from . import benchmark as bench

    started = time.monotonic()
    suite_ids, tasks = load_tasks(suites, config, download=True, progress=progress)
    by_suite: dict[str, list[dict]] = {sid: [] for sid in suite_ids}
    context = (getattr(worker, "plan", None) or {}).get("context") or getattr(worker.config, "context_size", 0)
    base_budget = MAX_TOKENS_DIRECT if getattr(worker.config, "reasoning_mode", "auto") == "off" else MAX_TOKENS_REASONING
    if on_step:
        on_step(0, len(tasks))

    consecutive_transport_errors = 0
    for index, task in enumerate(tasks, 1):
        if cancel.is_set():
            raise bench.Cancelled
        if getattr(worker, "state", "running") != "running":
            raise RuntimeError("Worker stopped during cybersecurity benchmark")
        progress(f"{SUITES[task.suite]['short']} {index}/{len(tasks)}")
        est_prompt = len(task.prompt.encode("utf-8")) // 3 + 256
        budget = base_budget
        if context:
            avail = context - est_prompt
            if avail < 128:
                by_suite[task.suite].append(dict(verdict="Context limit", score=None, refusal=False))
                if on_step:
                    on_step(index, len(tasks))
                continue
            budget = min(base_budget, avail)
        try:
            msg = bench.request(
                worker,
                cancel,
                [bench.user(task.prompt)],
                max_tokens=budget,
                seed=SEED,
            )
            graded = grade_answer(task.kind, task.expected, msg.get("content") or "")
            consecutive_transport_errors = 0
        except bench.ERRORS as exc:
            if getattr(worker, "state", "running") != "running":
                raise RuntimeError("Worker stopped during cybersecurity benchmark") from exc
            is_transport = (
                isinstance(exc, (OSError, bench.http.client.HTTPException))
                or (isinstance(exc, bench.Inconclusive) and str(exc).startswith("HTTP 5"))
            )
            if is_transport:
                consecutive_transport_errors += 1
                if consecutive_transport_errors >= MAX_CONSECUTIVE_TRANSPORT_ERRORS:
                    raise RuntimeError("Worker unreachable during cybersecurity benchmark") from exc
            else:
                consecutive_transport_errors = 0
            graded = dict(verdict="Inconclusive", score=None, refusal=False)
        by_suite[task.suite].append(graded)
        if on_step:
            on_step(index, len(tasks))

    suite_stats: dict[str, dict] = {}
    rates: list[float] = []
    total_scored = total_refusals = total_invalid = 0
    for sid in suite_ids:
        entries = by_suite[sid]
        scored = [e for e in entries if e["score"] is not None]
        refusals = sum(1 for e in entries if e["refusal"])
        invalid = sum(
            1 for e in entries
            if e["score"] is None or e["verdict"] in ("Unparsed", "Empty", "Refusal")
        )
        passed = sum(1 for e in scored if e["verdict"] == "Pass")
        suite_complete = bool(entries) and (len(scored) / len(entries)) >= MIN_COMPLETION_RATIO
        pct = round(100.0 * statistics.mean(e["score"] for e in scored), 2) if (scored and suite_complete) else None
        mads = [e["mad"] for e in scored if "mad" in e]
        within = [e["within_1"] for e in scored if "within_1" in e]
        exacts = [e["exact"] for e in scored if "exact" in e]
        total_scored += len(scored)
        total_refusals += refusals
        total_invalid += invalid
        if pct is not None:
            rates.append(pct)
        suite_stats[sid] = {
            "label": SUITES[sid]["label"],
            "short": SUITES[sid]["short"],
            "kind": SUITES[sid]["kind"],
            "score": pct,
            "passed": passed,
            "scored": len(scored),
            "total": len(entries),
            "refusals": refusals,
            "refusal_rate": round(100.0 * refusals / len(entries), 2) if entries else 0.0,
            "invalid": invalid,
            "mad": round(statistics.mean(mads), 3) if mads else None,
            "within_1_rate": round(100.0 * sum(within) / len(within), 2) if within else None,
            "exact_rate": round(100.0 * sum(exacts) / len(exacts), 2) if exacts else None,
        }

    total = len(tasks)
    if total > 0 and total_scored == 0:
        raise bench.Inconclusive("No cybersecurity tasks produced a scored response")
    all_suites_complete = bool(suite_ids) and len(rates) == len(suite_ids)
    overall = (
        round(statistics.mean(rates), 2)
        if (all_suites_complete and total and (total_scored / total) >= MIN_COMPLETION_RATIO)
        else None
    )
    return {
        "version": VERSION,
        "source": "localbench-cyber",
        "digest": suites_digest(suite_ids),
        "suite_ids": list(suite_ids),
        "overall": overall,
        "rating": rating(overall) if (overall is not None and total_scored == total) else None,
        "scored": total_scored,
        "total": total,
        "refusals": total_refusals,
        "refusal_rate": round(100.0 * total_refusals / total, 2) if total else 0.0,
        "invalid": total_invalid,
        "valid_rate": round(100.0 * (total - total_invalid) / total, 2) if total else 0.0,
        "seconds": round(time.monotonic() - started, 2),
        "suites": suite_stats,
    }
