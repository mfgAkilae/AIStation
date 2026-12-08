"""Start the installed Strata control server (`serve.server`) with its bundled dependencies."""

from __future__ import annotations

import json
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    # Match Strata's own workaround for CPython 3.12's _wmi worker-thread AV on Windows.
    sys.modules["_wmi"] = None

_COMPILED_FILES = ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")


def _is_compiled_tokenizer(folder: Path) -> bool:
    try:
        return folder.is_dir() and all(
            (folder / name).is_file() and (folder / name).stat().st_size > 0
            for name in _COMPILED_FILES
        )
    except OSError:
        return False


def _write_json_atomic(path: Path, data: dict) -> None:
    rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _compile_hf_tokenizer(raw_dir: Path, out_parent: Path, pre: str) -> Path:
    import strata_tokenizer

    out_parent.mkdir(parents=True, exist_ok=True)
    dst = out_parent / "tokenizer"
    dst.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(dir=str(out_parent), prefix=".tok-stage-"))
    try:
        strata_tokenizer.extract_hf(raw_dir, tmp_root, pre=pre)
        staged = tmp_root / "tokenizer"
        for extra in ("tokenizer_config.json", "generation_config.json"):
            if (raw_dir / extra).is_file() and not (staged / extra).is_file():
                shutil.copy2(raw_dir / extra, staged / extra)
        # Publish vocab.json last so it acts as the atomic completion marker
        for item in staged.iterdir():
            if item.is_file() and item.name != "vocab.json":
                os.replace(item, dst / item.name)
        vocab = staged / "vocab.json"
        if vocab.is_file():
            os.replace(vocab, dst / "vocab.json")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return dst


def _ensure_compiled_tokenizer(config_path: Path, hf_hint: str) -> None:
    """Compile HF `tokenizer.json` -> Strata `vocab.json`/`merges.txt`/`token_type.json` if missing."""
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(cfg, dict):
        return
    tok_raw = str(cfg.get("tokenizer") or "").strip()
    if not tok_raw:
        return
    tok_dir = Path(tok_raw)
    if _is_compiled_tokenizer(tok_dir):
        return

    raw_dir: Path | None = None
    if hf_hint:
        cand = Path(hf_hint)
        if (cand / "tokenizer.json").is_file():
            raw_dir = cand
    if raw_dir is None and (tok_dir / "tokenizer.json").is_file() and not (tok_dir / "vocab.json").is_file():
        raw_dir = tok_dir
    if raw_dir is None:
        return

    try:
        from strata_control import qwen4_family
        pre = str(getattr(qwen4_family, "TOKENIZER_PRE", "qwen35") or "qwen35")
    except Exception:
        pre = "qwen35"

    # Never overwrite the raw HF tokenizer.json in-place; compile into a sibling strata-pack/tokenizer dir.
    try:
        same_as_raw = tok_dir.resolve() == raw_dir.resolve()
    except OSError:
        same_as_raw = str(tok_dir) == str(raw_dir)
    out_parent = (raw_dir.parent / "strata-pack") if same_as_raw else (tok_dir.parent if tok_dir.name == "tokenizer" else tok_dir)

    try:
        compiled = _compile_hf_tokenizer(raw_dir, out_parent, pre)
    except OSError:
        # Fallback to config_path's always-writable data directory if the models folder is read-only
        compiled = _compile_hf_tokenizer(raw_dir, config_path.parent / "strata-pack", pre)

    if _is_compiled_tokenizer(compiled):
        if str(compiled.resolve()) != str(tok_dir):
            cfg["tokenizer"] = str(compiled.resolve())
            _write_json_atomic(config_path, cfg)
        print(f"[ai-station] Compiled Strata tokenizer -> {compiled}", flush=True)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: strata_runner.py <control_root> <config_json> [server args...]")
    control_root = Path(sys.argv.pop(1)).resolve()
    config_path = Path(sys.argv.pop(1)).resolve()

    extra_paths = [str(control_root), str(control_root / "tools")]
    for entry in reversed(extra_paths):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    os.chdir(control_root)

    hf_hint = os.environ.pop("AI_STATION_STRATA_HF_TOKENIZER", "").strip()
    _ensure_compiled_tokenizer(config_path, hf_hint)

    rest = list(sys.argv[1:])
    server_script = control_root / "serve" / "server.py"
    sys.argv = [
        str(server_script),
        "--engine", "strata",
        "--config", str(config_path),
        *rest,
    ]
    key = os.environ.pop("AI_STATION_STRATA_API_KEY", "").strip()
    if key:
        sys.argv.extend(["--api-key", key])
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
