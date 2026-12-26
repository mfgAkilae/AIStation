"""Start the installed Strata control server (`serve.server`) with its bundled dependencies."""

from __future__ import annotations

import collections
import importlib
import importlib.util
import json
import os
import re
import runpy
import shutil
import sys
import tempfile
import types
from pathlib import Path

if sys.platform == "win32":
    # Match Strata's own workaround for CPython 3.12's _wmi worker-thread AV on Windows.
    sys.modules["_wmi"] = None

_COMPILED_FILES = ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")

_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_TIGHT_TAIL_HISTORY_WORDS = 480
_TIGHT_TAIL_WINDOW_WORDS = 320
_TIGHT_TAIL_GRAM_WIDTH = 10
_TIGHT_TAIL_MIN_REPEATS = 5
_TIGHT_TAIL_MIN_COVERAGE = 0.55

_SEG_INIT_RE = re.compile(
    r"^([ \t]*)seg, wrap, leaving = \[\], False, False([ \t]*#.*)?$",
    re.MULTILINE,
)
_LOOP_BRANCH_RE = re.compile(
    r'^([ \t]*)if repeat_coverage >= LOOP_COVERAGE:\r?\n'
    r'\1([ \t]+)if self\.reasoning_loop_recovery == "stop":\r?\n'
    r'\1\2([ \t]+)looped = True([^\r\n]*)\r?\n'
    r'\1\2\3break',
    re.MULTILINE,
)
_WRAP_LOG_RE = re.compile(
    r'^([ \t]*)if wrap:\r?\n'
    r'\1([ \t]+)print\(f"\[strata\] thinking budget reached',
    re.MULTILINE,
)
_CONFIG_ALLOW_RE = re.compile(
    r'if recovery is not False and recovery not in \("stop", "recover"\):'
)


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
    if not isinstance(cfg, dict) or cfg.get("arch") == "muse-glimmer":
        # Control exports the native tokenizer from the Glimmer GGUF at first launch.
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


def _allow_strata_q4lite_ple_io(config_path: Path) -> None:
    """Permit `--ple-io` through Strata Control's `strata-q4-lite` flag whitelist on non-Halo cards.

    `q4_main.cpp` parses `--ple-io auto|direct|ram|mmap` on every GPU, while Strata Control's
    `STRATA_SERVE_FLAGS` only exposes it when `halo_q4_active()` is true. Without this hook,
    `qwen4_kind.strata_engine_args` strips `--ple-io mmap` on RDNA 4 and `strata-q4-lite` can
    fall back to unbuffered 4 KiB direct SSD reads when `VirtualLock`/`mlock` fails.
    """
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(cfg, dict):
        return
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    args = [str(a) for a in (cfg.get("args") or [])]
    if not exe.startswith("strata-q4-lite") or "--ple-io" not in args:
        return
    try:
        from strata_control import qwen4_family
        dict.__setitem__(qwen4_family.STRATA_SERVE_FLAGS, "--ple-io", 1)
        ignored = getattr(qwen4_family, "STRATA_SERVE_IGNORED", None)
        if ignored is not None and "--ple-io" in ignored:
            qwen4_family.STRATA_SERVE_IGNORED = frozenset(ignored) - {"--ple-io"}
    except Exception:
        pass


def _route_strata_dflash2_data_dir(config_path: Path, hint: str) -> None:
    """Resolve Strata's native Qwen4 DFlash-2 pack root when models and data dirs are separate.

    `serve.server.engine_args` passes `drafting.data_dir_of(args)` (inferred from `--pack`) into
    `drafting.apply`. When AI Station stores packs under `models_dir` and the packed DFlash-2 file
    under `storage_dir/strata-data/dflash2` (or reuses a sibling Strata install), redirect
    `data_dir_of` to `hint` only when the inferred folder lacks a Qwen4 DFlash-2 pack.
    """
    raw = hint.strip() or os.environ.get("STRATA_DATA_DIR", "").strip()
    if not raw:
        return
    target = Path(raw)
    if not (target / "dflash2").is_dir():
        return
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(cfg, dict) or str(cfg.get("drafting") or "").strip().lower() != "dflash2":
        return
    try:
        from strata_control import drafting
        orig = drafting.data_dir_of
        if getattr(orig, "_ai_station_dflash2_wrapped", False):
            return

        def _has_qwen4_pack(root: Path | None) -> bool:
            if root is None:
                return False
            df_dir = Path(root) / "dflash2"
            try:
                return df_dir.is_dir() and any(
                    (df_dir / n).is_file()
                    for n in (
                        getattr(drafting, "QWEN4_CONVERTED_NAME", "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"),
                        getattr(drafting, "QWEN4_PACK_NAME", "qwen4-35b-a3b-dflash2.q4_0.pack"),
                    )
                )
            except OSError:
                return False

        def _wrapped(args):
            found = orig(args)
            return found if _has_qwen4_pack(found) else target

        _wrapped._ai_station_dflash2_wrapped = True  # type: ignore[attr-defined]
        drafting.data_dir_of = _wrapped  # type: ignore[assignment]
    except Exception:
        pass


def tight_tail_repeat_coverage(text: str) -> float:
    """Detect tight high-frequency thinking loops (e.g. Qwen4 'Let me just do it...' rumination) before 2,000 words.

    Requires at least 320 word/punctuation tokens in the recent tail and >= 55% coverage by 10-token passages
    repeated at least 5 times inside those 320 tokens — high enough to avoid false positives on code/tables
    while breaking runaway deliberation loops on the first 512-token check.
    """
    words = _WORD_TOKEN_RE.findall(str(text or "").lower())[-_TIGHT_TAIL_HISTORY_WORDS:]
    if len(words) < _TIGHT_TAIL_WINDOW_WORDS:
        return 0.0
    tail = words[-_TIGHT_TAIL_WINDOW_WORDS:]
    width = _TIGHT_TAIL_GRAM_WIDTH
    grams = [tuple(tail[i:i + width]) for i in range(len(tail) - width + 1)]
    counts = collections.Counter(grams)
    covered: set[int] = set()
    for i, gram in enumerate(grams):
        if counts[gram] >= _TIGHT_TAIL_MIN_REPEATS:
            covered.update(range(i, i + width))
    cov = len(covered) / _TIGHT_TAIL_WINDOW_WORDS
    return cov if cov >= _TIGHT_TAIL_MIN_COVERAGE else 0.0


def enhanced_reasoning_repeat_coverage(orig_fn):
    """Wrap Strata's `reasoning_repeat_coverage` with early tight-tail detection for Qwen4 deliberation loops."""
    if getattr(orig_fn, "_ai_station_tight_tail_wrapped", False):
        return orig_fn

    def _wrapped(text: str) -> float:
        base_cov = float(orig_fn(text) or 0.0)
        if base_cov >= 0.25:
            return base_cov
        return max(base_cov, tight_tail_repeat_coverage(text))

    _wrapped._ai_station_tight_tail_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _install_repeat_coverage_hook() -> None:
    try:
        from serve.server_parts import base as server_base
        orig = getattr(server_base, "reasoning_repeat_coverage", None)
        if callable(orig):
            server_base.reasoning_repeat_coverage = enhanced_reasoning_repeat_coverage(orig)
    except Exception:
        pass


def server_supports_native_loop_wrap(source: str) -> bool:
    """True when Strata Control's `serve/server.py` already supports `reasoning_loop_recovery: "wrap"` natively."""
    if "parse_reasoning_loop_recovery" in source:
        return True
    return bool(re.search(r'recovery not in \([^)]*"wrap"', source))


def patch_server_source_for_loop_wrap(source: str) -> tuple[str, bool]:
    """In-memory PR #9103 `"wrap"` support for Strata Control 0.1.83-0.1.85 without mutating installed files.

    Returns `(possibly_patched_source, supported)`. When `"wrap"` is already native, returns `(source, True)`
    untouched. When any anchor is missing or ambiguous, returns `(source, False)` so the caller can degrade safely.
    """
    if server_supports_native_loop_wrap(source):
        return source, True

    patched, n1 = _SEG_INIT_RE.subn(
        r"\1seg, wrap, loop_wrap, leaving = [], False, False, False\2",
        source,
    )
    if n1 != 1:
        return source, False

    patched, n2 = _LOOP_BRANCH_RE.subn(
        lambda m: (
            f"{m.group(1)}if repeat_coverage >= LOOP_COVERAGE:\n"
            f'{m.group(1)}{m.group(2)}if self.reasoning_loop_recovery == "stop":\n'
            f"{m.group(1)}{m.group(2)}{m.group(3)}looped = True{m.group(4)}\n"
            f"{m.group(1)}{m.group(2)}{m.group(3)}break\n"
            f'{m.group(1)}{m.group(2)}if self.reasoning_loop_recovery == "wrap":\n'
            f"{m.group(1)}{m.group(2)}{m.group(3)}wrap = loop_wrap = True\n"
            f"{m.group(1)}{m.group(2)}{m.group(3)}break"
        ),
        patched,
    )
    if n2 != 1:
        return source, False

    patched, n3 = _WRAP_LOG_RE.subn(
        lambda m: (
            f"{m.group(1)}if loop_wrap:\n"
            f"{m.group(1)}{m.group(2)}recovery_count += 1\n"
            f"{m.group(1)}{m.group(2)}with self.status_lock:\n"
            f'{m.group(1)}{m.group(2)}{m.group(2)}st["reasoning_recoveries"] = recovery_count\n'
            f"{m.group(1)}{m.group(2)}if trace is not None:\n"
            f'{m.group(1)}{m.group(2)}{m.group(2)}trace["reasoning_recoveries"] = recovery_count\n'
            f'{m.group(1)}{m.group(2)}{m.group(2)}trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)\n'
            f'{m.group(1)}{m.group(2)}print(f"[strata] repeated reasoning detected at {{n}} tokens "\n'
            f'{m.group(1)}{m.group(2)}      f"(coverage={{repeat_coverage:.3f}}); wrapping up the thinking "\n'
            f'{m.group(1)}{m.group(2)}      \'(reasoning_loop_recovery: "wrap")\', flush=True)\n'
            f"{m.group(1)}elif wrap:\n"
            f'{m.group(1)}{m.group(2)}print(f"[strata] thinking budget reached'
        ),
        patched,
    )
    if n3 != 1:
        return source, False

    patched, n4 = _CONFIG_ALLOW_RE.subn(
        'if recovery is not False and recovery not in ("stop", "recover", "wrap"):',
        patched,
    )
    if n4 != 1:
        return source, False

    try:
        compile(patched, "<strata-serve-server>", "exec")
    except SyntaxError:
        return source, False
    return patched, True


def _run_server_with_loop_wrap(control_root: Path, config_path: Path) -> None:
    """Launch `serve.server`, enabling in-memory `"wrap"` loop recovery when requested by `config_path`."""
    want_wrap = False
    cfg: dict | None = None
    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cfg = loaded
            want_wrap = str(cfg.get("reasoning_loop_recovery") or "").strip().lower() == "wrap"
    except (OSError, ValueError):
        cfg = None

    if not want_wrap:
        if cfg and cfg.get("reasoning_loop_recovery"):
            _install_repeat_coverage_hook()
        runpy.run_module("serve.server", run_name="__main__")
        return

    server_script = control_root / "serve" / "server.py"
    try:
        source = server_script.read_text(encoding="utf-8")
    except OSError:
        source = ""

    if source and server_supports_native_loop_wrap(source):
        _install_repeat_coverage_hook()
        runpy.run_module("serve.server", run_name="__main__")
        return

    if "wrapping up the thinking (reasoning_loop_recovery)" in source and cfg is not None:
        # Newer Control versions close a looping thought themselves and call that "recover".
        cfg["reasoning_loop_recovery"] = "recover"
        _write_json_atomic(config_path, cfg)
        _install_repeat_coverage_hook()
        runpy.run_module("serve.server", run_name="__main__")
        return

    patched, ok = patch_server_source_for_loop_wrap(source) if source else ("", False)
    if not ok:
        if cfg is not None:
            cfg["reasoning_loop_recovery"] = False
            try:
                _write_json_atomic(config_path, cfg)
            except OSError:
                pass
        print(
            "[ai-station] Strata Control does not match loop-wrap hook; running with reasoning_loop_recovery=False",
            flush=True,
        )
        runpy.run_module("serve.server", run_name="__main__")
        return

    _install_repeat_coverage_hook()
    importlib.import_module("serve")
    spec = importlib.util.find_spec("serve.server")
    code = compile(patched, str(server_script), "exec")
    mod = types.ModuleType("__main__")
    mod.__file__ = str(server_script)
    mod.__package__ = "serve"
    mod.__spec__ = spec
    mod.__cached__ = None
    sys.modules["__main__"] = mod
    exec(code, mod.__dict__)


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
    df2_hint = os.environ.pop("AI_STATION_STRATA_DFLASH2_DATA_DIR", "").strip()
    _ensure_compiled_tokenizer(config_path, hf_hint)
    _allow_strata_q4lite_ple_io(config_path)
    _route_strata_dflash2_data_dir(config_path, df2_hint)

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
    _run_server_with_loop_wrap(control_root, config_path)


if __name__ == "__main__":
    main()
