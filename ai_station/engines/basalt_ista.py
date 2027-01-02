"""Self-contained pure-Python + NumPy converter: ISTA GSQ-RCO Qwen4 GGUF -> native Basalt 0.7.3 `.basalt` pack.

Preserves 100% of ISTA GSQ-RCO routed experts (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, Q4_K),
quantized dense projections (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0), output head, and Q8_0 PLE
table bit-for-bit. Converts only the 20 small BF16 attn_k/attn_v projections (20 MiB) to
Q8_0 so Basalt's native CUDA kernels serve every projection natively.

Drafters & Vision:
  - If an existing Basalt Qwen4 pack (MXFP8 or NVFP4) is passed via --base-pack, its
    dflash2, vision/*, and compatible mtp/* sections are grafted byte-for-byte.
  - Otherwise (100% standalone, zero base pack required), Dec-7 MTP (mtp/dense, mtp/experts)
    is extracted directly from blk.40 of the ISTA GGUF, draft_vocab is read from Basalt's
    bundled data/draft-vocab/qwen4-mtp.txt, vision comes from mmproj-Qwen4-35B-A3B-BF16.gguf,
    and optional DFlash-2 can be attached from a local RadixArk safetensors folder.

Licensed under MIT; container format and hc8/dflash2 layouts follow jesdga95/basalt v0.7.3.
"""

from __future__ import annotations

import argparse
import dataclasses
import errno
import json
import math
import os
import re
import runpy
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Callable

_STAGE_PREFIX = ".ai-station-building-"
_STAGE_MARKER = ".owner"
_STAGE_OUTPUTS = frozenset({
    "model.basalt", "model.basalt.part", "model.basalt.tmp", "model.basalt.tmp.part",
    "model.basalt.tmp.partial", "profile.json", "shard",
})


def move_no_replace(source: Path, dest: Path) -> None:
    """Atomically publish a file or directory on the same filesystem."""
    if os.name == "nt":
        source.rename(dest)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux" and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(dest), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(os.fsencode(source), os.fsencode(dest), 4)
    elif source.is_file():
        os.link(source, dest)
        source.unlink()
        return
    else:
        raise OSError(errno.ENOTSUP, "Atomic directory publication is unavailable", str(dest))
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dest))


def _stage_entry(path: Path, kind, device: int) -> os.stat_result:
    info = path.lstat()
    if (not info.st_ino or not kind(info.st_mode) or info.st_dev != device
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError(f"Unexpected staging entry: {path}")
    return info


def _stage_identity(stage: Path) -> tuple[os.stat_result, bytes]:
    parent = stage.parent.stat()
    info = _stage_entry(stage, stat.S_ISDIR, parent.st_dev)
    if (not stage.name.startswith(_STAGE_PREFIX) or stage.resolve() != stage.parent.resolve() / stage.name):
        raise OSError(f"Unexpected staging directory: {stage}")
    return info, f"AIStation stage v1 {stage.name} {info.st_dev}:{info.st_ino} ".encode()


def _lock_stage(handle, role: str) -> None:
    # Windows range locks are exclusive. Reserve separate bytes for parent and
    # child, and acquire both for recovery. POSIX flock supports shared readers.
    if os.name == "nt":
        import msvcrt

        handle.seek(4097 if role == "child" else 4096)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 2 if role == "cleanup" else 1)
    else:
        import fcntl

        flag = fcntl.LOCK_EX if role == "cleanup" else fcntl.LOCK_SH
        fcntl.flock(handle.fileno(), flag | fcntl.LOCK_NB)


@contextmanager
def _open_stage(stage: Path, role: str):
    info, identity = _stage_identity(stage)
    marker = stage / _STAGE_MARKER
    marker_info = _stage_entry(marker, stat.S_ISREG, info.st_dev)
    if marker_info.st_nlink != 1:
        raise OSError(f"Unexpected staging marker: {marker}")
    with marker.open("r+b", buffering=0) as handle:
        _lock_stage(handle, role)
        handle.seek(0)
        record = handle.read(512)
        output_inode = record[1 + len(identity):].strip()
        if (not os.path.samestat(marker_info, os.fstat(handle.fileno()))
                or not os.path.samestat(marker_info, marker.lstat())
                or not os.path.samestat(info, stage.lstat())
                or not record[1:].startswith(identity) or not output_inode.isdigit()
                or record[:1] not in ((b"A", b"R") if role == "cleanup" else (b"A",))):
            raise OSError(f"Staging ownership could not be verified: {stage}")
        yield handle, info, marker_info, int(output_inode)


def _reclaim_stage(stage: Path) -> None:
    """Remove only known scratch files in an inactive directory created by this protocol."""
    marker = stage / _STAGE_MARKER
    output = stage / "output"
    try:
        with _open_stage(stage, "cleanup") as (handle, info, marker_info, output_inode):
            if {entry.name for entry in stage.iterdir()} - {_STAGE_MARKER, output.name}:
                return
            # A just-spawned child must not adopt a stage once recovery starts.
            handle.seek(0)
            handle.write(b"R")
            handle.flush()
            if os.path.lexists(output):
                output_info = _stage_entry(output, stat.S_ISDIR, info.st_dev)
                if output_info.st_ino != output_inode:
                    return
                files = list(output.iterdir())
                if any(path.name not in _STAGE_OUTPUTS for path in files):
                    return
                entries = [(path, _stage_entry(path, stat.S_ISREG, info.st_dev)) for path in files]
                if any(entry.st_nlink != 1 for _, entry in entries):
                    return
                for path, entry in entries:
                    if not os.path.samestat(output_info, output.lstat()) or not os.path.samestat(entry, path.lstat()):
                        return
                    path.unlink()
                if not os.path.samestat(output_info, output.lstat()):
                    return
                output.rmdir()
        if os.path.samestat(info, stage.lstat()) and os.path.samestat(marker_info, marker.lstat()):
            marker.unlink()
            stage.rmdir()
    except (OSError, RuntimeError):
        # Active stages, foreign entries, and filesystem errors leave the directory alone.
        return


@contextmanager
def owned_build_stage(root: Path):
    """Allocate same-volume scratch space and reclaim abandoned stages on a subsequent build."""
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    for previous in root.glob(_STAGE_PREFIX + "*"):
        _reclaim_stage(previous)
    stage = Path(tempfile.mkdtemp(dir=root, prefix=_STAGE_PREFIX))
    _, identity = _stage_identity(stage)
    try:
        with (stage / _STAGE_MARKER).open("x+b", buffering=0) as marker:
            _lock_stage(marker, "parent")
            output = stage / "output"
            output.mkdir()
            marker.seek(0)
            marker.write(b"A" + identity + str(output.stat().st_ino).encode() + b"\n")
            marker.flush()
            yield output
    finally:
        _reclaim_stage(stage)


def managed_stage_for(path: Path) -> Path | None:
    stage = path.parent.parent
    if path.parent.name == "output" and stage.name.startswith(_STAGE_PREFIX):
        return stage
    return None


def run_stage_worker(stage: Path, script: str, args: list[str]) -> None:
    with _open_stage(stage, "child") as (_, info, _, output_inode):
        output = _stage_entry(stage / "output", stat.S_ISDIR, info.st_dev)
        if output.st_ino != output_inode:
            raise OSError(f"Unexpected staging output directory: {stage}")
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")


@contextmanager
def watch_conversion(proc: subprocess.Popen, cancelled: threading.Event | None):
    """Terminate a converter and its child process tree even if its output pipe stays silent."""
    finished = threading.Event()
    stop_lock = threading.Lock()
    watcher = None

    def stop():
        with stop_lock:
            if proc.poll() is not None:
                return
            if os.name == "nt":
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=10,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                if proc.poll() is None:
                    with suppress(ProcessLookupError, OSError):
                        proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError, OSError):
                            proc.kill()
                        with suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=5)
                else:
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)
            else:
                pgid = None
                with suppress(ProcessLookupError, PermissionError, OSError):
                    cand = os.getpgid(proc.pid)
                    if cand != os.getpgrp():
                        pgid = cand
                if pgid is not None:
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(pgid, signal.SIGTERM)
                else:
                    with suppress(ProcessLookupError, OSError):
                        proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if pgid is not None:
                        with suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pgid, signal.SIGKILL)
                    else:
                        with suppress(ProcessLookupError, OSError):
                            proc.kill()
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)

    def watch():
        while not finished.wait(0.1):
            if cancelled.is_set():
                stop()
                return

    if cancelled is not None:
        watcher = threading.Thread(target=watch, name="basalt-conversion-cancel", daemon=True)
        watcher.start()
    try:
        yield
    finally:
        finished.set()
        if watcher is not None:
            watcher.join()
        stop()
        if proc.stdout is not None:
            proc.stdout.close()

GGUF_MAGIC = b"GGUF"
BASALT_MAGIC = b"BASALTMF"
BASALT_VERSION = 2
BASALT_READ_VERSIONS = (2, 3)
TENSOR_ALIGN = 4096
DENSE_ALIGN = 64
GGUF_ALIGN = 32

# GGML quantization type id -> (name, block_elements, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})
DENSE_KIND = {"BF16": "4", "F16": "5", "F32": "2"}

# Target float forms required in Basalt's `dense` arena for Qwen4-Exp
QWEN4_FORM: dict[str, str] = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32",
    "ssm_dt.bias": "F32", "ssm_norm.weight": "F32",
}

NATIVE_PROJECTION_RE = re.compile(
    r"^blk\.\d+\.(attn_qkv|attn_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|"
    r"ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp)\.weight$"
)
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
MERGED_RE = re.compile(r"^(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight$")

REQUIRED_SECTIONS = frozenset({"meta", "dense", "dense.index", "experts", "experts.layout", "gguf", "hc8"})
REQUIRED_NVFP4_SECTIONS = frozenset(
    {"meta", "dense", "dense.index", "dense_i8", "experts", "experts.layout", "gguf", "hc_fp8", "head_i8"}
)
I8_ALIGN = 256

# HF checkpoint tensor suffix -> (GGUF suffix, kind, transform) matching Basalt tools/convert/checkpoint.py
HF_LAYER_MAP: dict[str, tuple[str, str, str]] = {
    "attn_hyper_connection.block_inject_weight.weight": ("hc_attn_inject.weight", "BF16", "id"),
    "attn_hyper_connection.hc_norm.weight": ("hc_attn_norm.weight", "F32", "norm"),
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", "BF16", "id"),
    "attn_hyper_connection.input_mix_weight_up.weight": ("hc_attn_up.weight", "BF16", "id"),
    "mlp_hyper_connection.block_inject_weight.weight": ("hc_ffn_inject.weight", "BF16", "id"),
    "mlp_hyper_connection.hc_norm.weight": ("hc_ffn_norm.weight", "F32", "norm"),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("hc_ffn_down.weight", "BF16", "id"),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("hc_ffn_up.weight", "BF16", "id"),
    "linear_attn.A_log": ("ssm_a", "F32", "negexp"),
    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "F32", "gconv"),
    "linear_attn.dt_bias": ("ssm_dt.bias", "F32", "heads"),
    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "BF16", "heads"),
    "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "BF16", "heads"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "MAT", "vrows"),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight", "MAT", "zrows"),
    "linear_attn.norm.weight": ("ssm_norm.weight", "F32", "id"),
    "linear_attn.out_proj.weight": ("ssm_out.weight", "MAT", "vcols"),
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "MAT", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
    "ple.conv1d.weight": ("ple_conv1d.weight", "F16", "conv"),
    "ple.key_proj.weight": ("ple_key.weight", "BF16", "id"),
    "ple.value_proj.weight": ("ple_value.weight", "BF16", "id"),
    "ple.norm_conv.weight": ("ple_norm_conv.weight", "F32", "norm"),
    "ple.norm_key.weight": ("ple_norm_key.weight", "F32", "norm"),
    "ple.norm_query.weight": ("ple_norm_query.weight", "F32", "norm"),
    "self_attn.indexer.k_layernorm.weight": ("indexer.k_norm.weight", "F32", "norm"),
    "self_attn.indexer.q_layernorm.weight": ("indexer.q_norm.weight", "F32", "norm"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32", "norm"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32", "norm"),
    "self_attn.k_proj.weight": ("attn_k.weight", "MAT", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "MAT", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "MAT", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "MAT", "id"),
}
HF_INDEXER_QK = "self_attn.indexer.index_qk_proj.weight"
GGUF_TO_HF_LAYER: dict[str, tuple[str, str, str]] = {
    gguf_suf: (hf_suf, kind, how) for hf_suf, (gguf_suf, kind, how) in HF_LAYER_MAP.items()
}
GGML_NAME_TO_ID: dict[str, int] = {name: tid for tid, (name, _, _) in GGML_TYPES.items()}
PEFT_MODULE_TO_GGUF: dict[str, tuple[str, str]] = {
    "self_attn.q_proj": ("attn_q.weight", "id"),
    "self_attn.k_proj": ("attn_k.weight", "id"),
    "self_attn.v_proj": ("attn_v.weight", "id"),
    "self_attn.o_proj": ("attn_output.weight", "id"),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp.weight", "id"),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp.weight", "id"),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp.weight", "id"),
    "linear_attn.in_proj_qkv": ("attn_qkv.weight", "vrows"),
    "linear_attn.in_proj_z": ("attn_gate.weight", "zrows"),
    "linear_attn.out_proj": ("ssm_out.weight", "vcols"),
}

# Minimum expected size for a valid converted ISTA Qwen4 pack (weights + Q8_0 PLE >= 30 GiB)
MIN_ISTA_PACK_BYTES = 30 * (1024 ** 3)


def verify_pack_header(
    path: Path | str,
    *,
    min_bytes: int = MIN_ISTA_PACK_BYTES,
    required_sections: frozenset[str] = REQUIRED_SECTIONS,
) -> bool:
    """Fast (< 1 ms) structural check of a single-file `.basalt` v2/v3 container header and required sections."""
    try:
        path = Path(path)
        st = path.stat()
        if not path.is_file() or st.st_size < max(65536, min_bytes):
            return False
        with path.open("rb") as fh:
            hdr = fh.read(65536)
        if len(hdr) < 65536:
            return False
        magic, ver, n_sec, fbytes, part, extra = struct.unpack_from("<8sIIQBB", hdr, 0)
        if magic != BASALT_MAGIC or ver not in BASALT_READ_VERSIONS or fbytes != st.st_size:
            return False
        if ver == 3 and (part != 0 or extra != 0):
            return False
        if n_sec < len(required_sections) or n_sec > 511:
            return False
        names: set[str] = set()
        for i in range(n_sec):
            pos = 64 + i * 128
            sname = hdr[pos:pos + 64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
            off, sz = struct.unpack_from("<QQ", hdr, pos + 64)
            if off + sz > st.st_size:
                return False
            names.add(sname)
        return required_sections.issubset(names)
    except OSError:
        return False


def pack_sections(path: Path | str) -> set[str]:
    """Return the set of section names in a `.basalt` v2/v3 file (empty on error)."""
    try:
        path = Path(path)
        with path.open("rb") as fh:
            hdr = fh.read(65536)
        if len(hdr) < 65536:
            return set()
        magic, ver, n_sec, _ = struct.unpack_from("<8sIIQ", hdr, 0)
        if magic != BASALT_MAGIC or ver not in BASALT_READ_VERSIONS or n_sec > 511:
            return set()
        out: set[str] = set()
        for i in range(n_sec):
            pos = 64 + i * 128
            out.add(hdr[pos:pos + 64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore"))
        return out
    except OSError:
        return set()


# =============================================================================
# MINIMAL GGUF v3 READER (stdlib-only)
# =============================================================================

_GGUF_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_FIXED_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclasses.dataclass
class GgufTensor:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    def expected_bytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise ValueError(f"{self.name}: unsupported GGML type id {self.type_id}")
        _, blk_elems, blk_bytes = info
        elems = math.prod(int(d) for d in self.shape)
        if elems % blk_elems != 0:
            raise ValueError(f"{self.name}: {elems} elements not divisible by block size {blk_elems}")
        return (elems // blk_elems) * blk_bytes


class GgufShard:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.metadata: dict = {}
        self.tensors: list[GgufTensor] = []
        self.data_start: int = 0
        self._parse()

    def _parse(self) -> None:
        with self.path.open("rb") as fh:
            if fh.read(4) != GGUF_MAGIC:
                raise ValueError(f"{self.path}: not a GGUF file")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if ver != 3:
                raise ValueError(f"{self.path}: unsupported GGUF v{ver}")
            if n_kv > 100_000 or n_tensors > 1_000_000:
                raise ValueError("Invalid GGUF header counts")
            # Local conversions also inspect user-selected GGUFs. Bound metadata reads independently of file size.
            remaining_items = 4_000_000

            def _str() -> str:
                n = struct.unpack("<Q", fh.read(8))[0]
                if n > 16 << 20 or fh.tell() + n > 256 << 20:
                    raise ValueError("GGUF metadata too large")
                return fh.read(n).decode("utf-8", errors="replace")

            def _val(vt: int):
                nonlocal remaining_items
                if vt == 7:
                    return bool(struct.unpack("<B", fh.read(1))[0])
                if vt in _GGUF_FIXED:
                    return struct.unpack(_GGUF_FIXED[vt], fh.read(_GGUF_FIXED_SZ[vt]))[0]
                if vt == 8:
                    return _str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    remaining_items -= cnt
                    if remaining_items < 0 or et == 9:
                        raise ValueError("Invalid GGUF array")
                    if et in _GGUF_FIXED and et != 7:
                        raw = fh.read(_GGUF_FIXED_SZ[et] * cnt)
                        return list(struct.unpack(f"<{cnt}{_GGUF_FIXED[et][1]}", raw))
                    return [_val(et) for _ in range(cnt)]
                raise ValueError(f"unknown GGUF value type {vt}")

            for _ in range(n_kv):
                k = _str()
                vt = struct.unpack("<I", fh.read(4))[0]
                self.metadata[k] = _val(vt)
            for _ in range(n_tensors):
                name = _str()
                nd = struct.unpack("<I", fh.read(4))[0]
                if not 1 <= nd <= 4:
                    raise ValueError("Invalid GGUF tensor dimensions")
                dims = list(struct.unpack(f"<{nd}Q", fh.read(8 * nd)))
                tid, off = struct.unpack("<IQ", fh.read(12))
                tname = GGML_TYPES.get(tid, (f"TYPE_{tid}", 1, 1))[0]
                self.tensors.append(GgufTensor(name, dims, tid, tname, off))
            align = int(self.metadata.get("general.alignment") or GGUF_ALIGN)
            if align <= 0 or align & (align - 1):
                raise ValueError("Invalid GGUF alignment")
            pos = fh.tell()
            self.data_start = ((pos + align - 1) // align) * align


def _vocab_only_gguf(path: Path) -> bytes:
    """Build a vocab-only GGUF (metadata without tensors or split.* keys) for Basalt's vision sidecar."""
    def _skip(buf: bytes, pos: int, vt: int) -> int:
        if vt in _GGUF_FIXED_SZ:
            end = pos + _GGUF_FIXED_SZ[vt]
            if end > len(buf):
                raise struct.error("truncated")
            return end
        if vt == 8:
            if pos + 8 > len(buf):
                raise struct.error("truncated")
            n = struct.unpack_from("<Q", buf, pos)[0]
            end = pos + 8 + n
            if end > len(buf):
                raise struct.error("truncated")
            return end
        if vt == 9:
            if pos + 12 > len(buf):
                raise struct.error("truncated")
            et, cnt = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if et in _GGUF_FIXED_SZ:
                end = pos + _GGUF_FIXED_SZ[et] * cnt
                if end > len(buf):
                    raise struct.error("truncated")
                return end
            for _ in range(cnt):
                pos = _skip(buf, pos, et)
            return pos
        raise ValueError(f"unknown GGUF type {vt}")

    size = 8 << 20
    entries: list[tuple[str, bytes]] = []
    with path.open("rb") as fh:
        while True:
            fh.seek(0)
            buf = fh.read(size)
            try:
                if buf[:4] != GGUF_MAGIC:
                    raise ValueError(f"{path}: not a GGUF")
                ver, _, n_kv = struct.unpack_from("<IQQ", buf, 4)
                if ver != 3:
                    raise ValueError(f"GGUF v{ver}")
                pos = 24
                entries = []
                for _ in range(n_kv):
                    start = pos
                    klen = struct.unpack_from("<Q", buf, pos)[0]
                    kend = pos + 8 + klen
                    if kend + 4 > len(buf):
                        raise struct.error("truncated")
                    key = buf[pos + 8:kend].decode("utf-8", "replace")
                    vt = struct.unpack_from("<I", buf, kend)[0]
                    pos = _skip(buf, kend + 4, vt)
                    entries.append((key, buf[start:pos]))
                break
            except struct.error:
                if len(buf) < size:
                    raise
                size *= 4
    kept = [raw for k, raw in entries if not k.startswith("split.")]
    body = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, len(kept)) + b"".join(kept)
    return body + b"\x00" * (-len(body) % GGUF_ALIGN)


# =============================================================================
# NUMPY QUANTIZATION & HC8 / MTP / DFLASH2 CODECS (imported lazily inside convert)
# =============================================================================

def _json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    return v


def _form_of(name: str) -> str | None:
    suf = name.split(".", 2)[2] if name.startswith("blk.") and name.count(".") >= 2 else name
    return QWEN4_FORM.get(suf)


def safetensors_header(path: Path) -> tuple[int, dict]:
    """Read and validate a safetensors header without reading the tensor data."""
    if not path.is_file():
        raise ValueError(f"{path}: missing safetensors file")
    with path.open("rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        hlen = int.from_bytes(fh.read(8), "little")
        if not 2 <= hlen <= min(100_000_000, size - 9):
            raise ValueError(f"{path}: invalid safetensors header length")
        header = json.loads(fh.read(hlen))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: expected a safetensors header object")
    header.pop("__metadata__", None)
    if not header:
        raise ValueError(f"{path}: no tensors in safetensors header")
    base = 8 + hlen
    data_end = 0
    for name, info in header.items():
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= size - base):
            raise ValueError(f"{path}: invalid or truncated safetensors data for {name}")
        data_end = max(data_end, offsets[1])
    if data_end != size - base:
        raise ValueError(f"{path}: safetensors data length does not match the header")
    return base, header


def _index_safetensors_dir(st_dir: Path | None, files: dict[str, Path] | None = None,
                           *, adapter: bool = False) -> dict[str, tuple[Path, int, str, list[int]]]:
    """Index the explicitly selected shards, or the shards in a manually supplied directory."""
    if files is None:
        if st_dir is None or not st_dir.is_dir():
            raise ValueError(f"Missing safetensors override directory: {st_dir}")
        files = {path.name: path for path in st_dir.iterdir()}
    if adapter:
        files = {"adapter_model.safetensors": files["adapter_model.safetensors"]}
    index = files.get("model.safetensors.index.json")
    by_shard = {}
    out: dict[str, tuple[Path, int, str, list[int]]] = {}
    for shard, path in sorted(files.items()):
        if not shard.endswith(".safetensors"):
            continue
        base, hdr = safetensors_header(path)
        by_shard[shard] = set(hdr)
        for name, info in hdr.items():
            if name in out:
                raise ValueError(f"{path}: duplicate override tensor {name}")
            start, end = info["data_offsets"]
            dtype, shape = info.get("dtype"), info.get("shape")
            if (not isinstance(dtype, str) or not isinstance(shape, list)
                    or any(type(dim) is not int or dim < 0 for dim in shape)):
                raise ValueError(f"{path}: invalid safetensors type or shape for {name}")
            width = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
            if width and end - start != width * math.prod(shape):
                raise ValueError(f"{path}: invalid safetensors data length for {name}")
            out[name] = (path, base + start, dtype, shape)
    if not out:
        raise ValueError(f"No safetensors override tensors found in {st_dir or 'the manifest'}")
    if index is not None:
        data = json.loads(index.read_text(encoding="utf-8"))
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weights, dict) or not weights or not all(isinstance(shard, str) for shard in weights.values()):
            raise ValueError(f"{index}: invalid safetensors weight_map")
        # A pinned BF16 diff intentionally uses only the changed shards of a full checkpoint.
        expected = {shard: set() for shard in by_shard}
        for name, shard in weights.items():
            if shard in expected:
                expected[shard].add(name)
        for shard, names in by_shard.items():
            if names != expected[shard]:
                raise ValueError(f"{index}: tensor manifest does not match {files[shard]}")
    return out


def _read_safetensors_f32(entry: tuple[Path, int, str, list[int]], np):
    path, off, dtype, shape = entry
    count = math.prod(shape) if shape else 1
    if dtype == "BF16":
        u16 = np.fromfile(path, dtype="<u2", count=count, offset=off)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        arr = np.fromfile(path, dtype="<f2", count=count, offset=off).astype(np.float32)
    elif dtype == "F32":
        arr = np.fromfile(path, dtype="<f4", count=count, offset=off)
    else:
        raise ValueError(f"{path.name}: unsupported safetensors dtype {dtype}")
    return arr.reshape(shape) if shape else arr


def _lora_pairs(index: dict) -> dict[str, tuple[str, str]]:
    a_suffix, b_suffix = ".lora_A.weight", ".lora_B.weight"
    stems = {name[:-len(a_suffix)] for name in index if name.endswith((a_suffix, b_suffix))}
    if not stems:
        raise ValueError("No LoRA tensor pairs found in the adapter")
    pairs = {}
    for stem in sorted(stems):
        pair = (stem + a_suffix, stem + b_suffix)
        if any(name not in index for name in pair):
            raise ValueError(f"Incomplete LoRA tensor pair: {stem}")
        pairs[stem] = pair
    return pairs


def _gdn_block_source(v_heads: int, k_heads: int, np):
    j = np.arange(v_heads)
    return (j % k_heads) * (v_heads // k_heads) + j // k_heads


def _gdn_index(n: int, first: int, v_heads: int, k_heads: int, head: int, np):
    idx = np.arange(n)
    blocks = (n - first) // head
    idx[first:] = first + (_gdn_block_source(v_heads, k_heads, np)[:blocks, None] * head + np.arange(head)).reshape(-1)
    return idx


def _apply_hf_transform(arr, how: str, *, v_heads: int, k_heads: int, head: int, np):
    if how == "id":
        return np.ascontiguousarray(arr, dtype=np.float32)
    if how == "norm":
        return np.ascontiguousarray(arr.astype(np.float32) + np.float32(1.0), dtype=np.float32)
    if how == "heads":
        return np.ascontiguousarray(arr[_gdn_block_source(v_heads, k_heads, np)], dtype=np.float32)
    if how == "negexp":
        x = (-np.exp(arr.astype(np.float64))).astype(np.float32)
        return np.ascontiguousarray(x[_gdn_block_source(v_heads, k_heads, np)], dtype=np.float32)
    if how == "conv":
        return np.ascontiguousarray(arr.reshape(arr.shape[0], -1), dtype=np.float32)
    if how == "gconv":
        c = arr.reshape(arr.shape[0], -1)
        idx = _gdn_index(c.shape[0], 2 * k_heads * head, v_heads, k_heads, head, np)
        return np.ascontiguousarray(c[idx], dtype=np.float32)
    if how == "vrows":
        idx = _gdn_index(arr.shape[0], 2 * k_heads * head, v_heads, k_heads, head, np)
        return np.ascontiguousarray(arr[idx], dtype=np.float32)
    if how == "zrows":
        idx = _gdn_index(arr.shape[0], 0, v_heads, k_heads, head, np)
        return np.ascontiguousarray(arr[idx], dtype=np.float32)
    if how == "vcols":
        idx = _gdn_index(arr.shape[1], 0, v_heads, k_heads, head, np)
        return np.ascontiguousarray(arr[:, idx], dtype=np.float32)
    raise ValueError(f"Unsupported HF transform: {how}")


def _i8_quantize_rows(x, scale: str, np):
    """Exact match to Basalt tools/convert/checkpoint.py:i8_quantize."""
    sdt = np.float32 if scale == "fp32" else np.float16
    sq = (np.abs(x).max(axis=1) / np.float32(127.0)).astype(sdt)
    s = sq.astype(np.float32)
    q = np.clip(np.rint(x / np.where(s > 0, s, np.float32(1.0))[:, None]), -127.0, 127.0) * (s > 0)[:, None]
    return q.astype(np.int8), sq


def _read_dense_i8_tensor(pack_path: Path, pack_mf, meta_d8: dict, tname: str, np):
    """Decode one int8-row projection `[out, in]` from a `.basalt` pack's `dense_i8` section."""
    rec = (meta_d8.get("tensors") or {}).get(tname)
    if rec is None:
        return None
    sec_off, _ = pack_mf.section("dense_i8")
    k = int(rec["in"])
    n = int(rec["out"])
    off = int(rec["offset"])
    soff = int(rec["scales_offset"])
    sdt = "<f2" if str(meta_d8.get("scale") or "fp32").lower() == "fp16" else "<f4"
    codes = np.fromfile(pack_path, dtype=np.int8, count=n * k, offset=sec_off + off).reshape(n, k)
    scales = np.fromfile(pack_path, dtype=sdt, count=n, offset=sec_off + soff).astype(np.float32)
    return codes.astype(np.float32) * scales[:, None]


def convert_ista_to_basalt(
    shard1: Path,
    shard2: Path | None,
    out_path: Path,
    *,
    name: str,
    basalt_root: Path,
    base_pack: Path | None = None,
    mmproj_path: Path | None = None,
    dflash2_dir: Path | None = None,
    ple_shard: Path | None = None,
    bf16_override_dir: Path | None = None,
    bf16_files: dict[str, Path] | None = None,
    dense_i8_source_pack: Path | None = None,
    lora_dir: Path | None = None,
    lora_files: dict[str, Path] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Convert an ISTA GSQ-RCO Qwen4 GGUF (1 or 2 shards, optional Q8_0 PLE / BF16 / dense_i8 / LoRA overrides)
    into a verified Basalt 0.7.3 `.basalt` pack."""
    import numpy as np

    tools_dir = basalt_root / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    from model_file import ModelFile, ModelWriter
    import tokenizer as basalt_tok
    try:
        import ggufq as basalt_ggufq
    except ImportError:
        basalt_ggufq = None

    def _emit(done: int, total: int, stage: str) -> None:
        if progress_cb:
            progress_cb(done, total, stage)

    def _check_cancel() -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("Conversion cancelled")

    # ---- Numeric helpers ----
    def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        # Round to nearest even (IEEE 754)
        lsb = (u >> 16) & np.uint32(1)
        return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype("<u2")

    def dequant_q8_0(raw: np.ndarray) -> np.ndarray:
        blocks = raw.reshape(-1, 34)
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        qs = blocks[:, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(-1)

    def dequant_q4_k(raw: np.ndarray) -> np.ndarray:
        blocks = raw.reshape(-1, 144)
        nb = blocks.shape[0]
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)
        sc_raw = blocks[:, 4:16].reshape(nb, 3, 4)
        d_s, m_s, md_s = np.split(sc_raw, 3, axis=-2)
        sc = np.concatenate([d_s & 0x3F, (md_s & 0x0F) | ((d_s >> 2) & 0x30)], axis=-1).reshape(nb, 8)
        mn = np.concatenate([m_s & 0x3F, (md_s >> 4) | ((m_s >> 2) & 0x30)], axis=-1).reshape(nb, 8)
        d_eff = (d * sc.astype(np.float32)).reshape(nb, 8, 1)
        dm_eff = (dmin * mn.astype(np.float32)).reshape(nb, 8, 1)
        qs = blocks[:, 16:].reshape(nb, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
        qs = (qs & np.uint8(0x0F)).reshape(nb, 8, 32).astype(np.float32)
        return (d_eff * qs - dm_eff).reshape(-1)

    def quant_q8_0(x: np.ndarray) -> bytes:
        b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
        nb = b.shape[0]
        if nb == 0:
            return b""
        out = np.empty((nb, 34), dtype=np.uint8)
        step = min(nb, 4096)
        zero, one, half, c127 = np.float32(0.0), np.float32(1.0), np.float32(0.5), np.float32(127.0)
        for i in range(0, nb, step):
            j = min(i + step, nb)
            bc = b[i:j]
            vc = np.abs(bc)
            d = vc.max(axis=1) / c127
            inv = np.where(d > zero, one / np.where(d > zero, d, one), zero).astype(np.float32)
            scaled = bc * inv[:, None]
            mag = np.floor(np.abs(scaled) + half)
            q = np.sign(scaled) * mag
            out[i:j, :2] = d.astype(np.float16).view(np.uint8).reshape(j - i, 2)
            out[i:j, 2:] = np.clip(q, -127.0, 127.0).astype(np.int8).view(np.uint8)
        return out.tobytes()

    q2_factors = np.linspace(0.5, 1.0, 17, dtype=np.float32)

    def quant_q2_0_blocks(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1, 64)
        nb = arr.shape[0]
        if nb == 0:
            return np.empty((0, 18), dtype=np.uint8)
        out = np.empty((nb, 18), dtype=np.uint8)
        step = min(nb, 2048)
        zero, one, lo, hi = np.float32(0.0), np.float32(1.0), np.float32(-1.0), np.float32(2.0)
        for i in range(0, nb, step):
            j = min(i + step, nb)
            xc = arr[i:j]
            amax = np.abs(xc).max(axis=1, keepdims=True)
            best_err = np.full((j - i, 1), np.inf, dtype=np.float32)
            best_d = np.zeros_like(amax)
            for f in q2_factors:
                dc = amax * f
                inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
                bc = np.clip(np.rint(xc * inv), lo, hi)
                ec = np.square(bc * dc - xc).sum(axis=1, keepdims=True)
                better = ec < best_err
                np.copyto(best_err, ec, where=better)
                np.copyto(best_d, dc, where=better)
            d16 = best_d.astype(np.float16)
            dc = d16.astype(np.float32)
            inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
            bc = np.clip(np.rint(xc * inv), lo, hi) + one
            c = bc.astype(np.uint8).reshape(j - i, 16, 4)
            out[i:j, :2] = d16.view(np.uint8).reshape(j - i, 2)
            out[i:j, 2:] = c[:, :, 0] | (c[:, :, 1] << np.uint8(2)) | (c[:, :, 2] << np.uint8(4)) | (c[:, :, 3] << np.uint8(6))
        return out

    def mtp_q2_0_blob(gate_f: np.ndarray, up_f: np.ndarray, down_f: np.ndarray, h_dim: int, ff_dim: int) -> bytes:
        """Pack one MTP expert into Basalt's planar Q2_0 blob: interleaved gate/up + down codes, then fp16 scales."""
        g_b = quant_q2_0_blocks(gate_f).reshape(ff_dim, h_dim // 64, 18)
        u_b = quant_q2_0_blocks(up_f).reshape(ff_dim, h_dim // 64, 18)
        d_b = quant_q2_0_blocks(down_f).reshape(h_dim, ff_dim // 64, 18)
        inter = np.empty((2 * ff_dim, h_dim // 64, 18), dtype=np.uint8)
        inter[0::2] = g_b
        inter[1::2] = u_b
        return b"".join((
            inter[:, :, 2:].tobytes(),
            d_b[:, :, 2:].tobytes(),
            inter[:, :, :2].tobytes(),
            d_b[:, :, :2].tobytes(),
        ))

    def dequant_tensor(raw: np.ndarray, tname: str, type_id: int | None = None) -> np.ndarray:
        if tname == "F32":
            return raw.view("<f4")
        if tname == "F16":
            return raw.view("<f2").astype(np.float32)
        if tname == "BF16":
            return bf16_to_f32(raw.view("<u2"))
        if tname == "Q8_0":
            return dequant_q8_0(raw)
        if tname == "Q4_K":
            return dequant_q4_k(raw)
        if basalt_ggufq is not None:
            tid = type_id if type_id is not None else GGML_NAME_TO_ID.get(tname)
            if tid is not None:
                return basalt_ggufq.dequantize(raw, basalt_ggufq.GGMLQuantizationType(tid)).reshape(-1)
        raise ValueError(f"Unsupported dequant type in converter: {tname}")

    def hc8_quantize(w_u16: np.ndarray) -> bytes:
        rows, cols = w_u16.shape
        x = (w_u16.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // 32, 32)
        amax = np.abs(x).max(axis=2)
        with np.errstate(over="ignore"):
            h = (amax / np.float32(127.0)).astype(np.float16)
        s = h.astype(np.float32)[:, :, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.clip(np.rint(x / s), np.float32(-127.0), np.float32(127.0))
        q = np.where(s > 0, v, np.float32(0.0)).astype(np.int8)
        srow = ((cols // 32) + 7) & ~7
        scales = np.zeros((rows, srow), dtype=np.uint16)
        scales[:, : cols // 32] = h.view(np.uint16)
        return q.tobytes() + scales.astype("<u2").tobytes()

    def hc8_table(copies: list[tuple[str, int, int, bytes]]) -> bytes:
        hdr_s = struct.Struct("<8sII")
        ent_s = struct.Struct("<128sIIIIQQ")
        at = ((hdr_s.size + len(copies) * ent_s.size + 255) // 256) * 256
        entries: list[bytes] = []
        blobs: list[tuple[int, bytes]] = []
        for cname, rows, cols, blob in copies:
            srow = ((cols // 32) + 7) & ~7
            entries.append(ent_s.pack(cname.encode("utf-8"), rows, cols, srow, 0, at, len(blob)))
            blobs.append((at, blob))
            at = ((at + len(blob) + 255) // 256) * 256
        out = bytearray(hdr_s.pack(b"BASALTH8", 1, len(copies)) + b"".join(entries))
        for off, blob in blobs:
            out += b"\x00" * (off - len(out))
            out += blob
        return bytes(out)

    # ---- Step 1: Parse GGUF shards ----
    _emit(0, 100, "Reading ISTA GGUF headers")
    s1 = GgufShard(shard1)
    shards = [s1]
    if shard2 is not None and shard2 != shard1:
        shards.append(GgufShard(shard2))
    s_ple: GgufShard | None = None
    if ple_shard is not None and ple_shard.is_file():
        s_ple = GgufShard(ple_shard)
    mmaps: dict[Path, np.ndarray] = {}

    def raw_bytes(shard: GgufShard, t: GgufTensor) -> np.ndarray:
        if shard.path not in mmaps:
            mmaps[shard.path] = np.memmap(shard.path, dtype=np.uint8, mode="r")
        a = shard.data_start + t.offset
        data = mmaps[shard.path][a:a + t.expected_bytes()]
        # A slice past the end of the file is silently short and would shift every expert behind it.
        if len(data) != t.expected_bytes():
            raise ValueError(f"{shard.path.name} is truncated: {t.name} has {len(data)} of {t.expected_bytes()} bytes")
        return data

    kv: dict = {}
    for sh in shards:
        for k, v in sh.metadata.items():
            kv.setdefault(k, _json_safe(v))
    if kv.get("general.architecture") != "qwen4exp":
        raise ValueError(f"{shard1.name}: expected qwen4exp architecture, got {kv.get('general.architecture')!r}")

    # Collect raw tensor table, separating blk.40 (nextn MTP) from main layers
    where_all: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for sh in shards:
        for t in sh.tensors:
            where_all[t.name] = (sh, t)
    if s_ple is not None:
        for t in s_ple.tensors:
            if t.name == "per_layer_token_embd.weight":
                where_all[t.name] = (s_ple, t)

    nextn_k = int(kv.get("qwen4exp.nextn_predict_layers") or 0)
    n_blocks_raw = int(kv.get("qwen4exp.block_count") or 0)
    mtp_block_ids = set(range(n_blocks_raw - nextn_k, n_blocks_raw)) if nextn_k > 0 else set()
    mtp_tensors: dict[str, tuple[GgufShard, GgufTensor]] = {}
    where: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for tname, pair in where_all.items():
        m = re.match(r"^blk\.(\d+)\.", tname)
        if m and int(m.group(1)) in mtp_block_ids:
            mtp_tensors[tname] = pair
        else:
            where[tname] = pair

    # Trim per-layer metadata from 41 -> 40 blocks
    if nextn_k > 0:
        kv.pop("qwen4exp.nextn_predict_layers", None)
        kv["qwen4exp.block_count"] = n_blocks_raw - nextn_k
        for k in list(kv.keys()):
            if k.startswith("qwen4exp.") and isinstance(kv[k], list) and len(kv[k]) == n_blocks_raw:
                kv[k] = kv[k][: n_blocks_raw - nextn_k]

    # Split llama.cpp merged projections into separate views
    S_sz = int(kv.get("qwen4exp.ssm.state_size", 128))
    k_heads = int(kv.get("qwen4exp.ssm.group_count", 16))
    v_heads = int(kv.get("qwen4exp.ssm.time_step_rank", 32))
    lowrank = int(kv.get("qwen4exp.hyper_connection.low_rank", 256))
    hc_cnt = int(kv.get("qwen4exp.hyper_connection.count", 4))
    halves = {
        "attn_qkv_gate": (("attn_qkv", 2 * k_heads * S_sz + v_heads * S_sz), ("attn_gate", v_heads * S_sz)),
        "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
        "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc_cnt)),
        "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc_cnt)),
    }
    split_where: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for tname, (sh, t) in where.items():
        mm = MERGED_RE.match(tname)
        if not mm:
            split_where[tname] = (sh, t)
            continue
        parts = halves[mm.group(2)]
        rows = int(t.shape[1])
        row_bytes = t.expected_bytes() // rows
        at = 0
        for part, cnt in parts:
            pname = f"{mm.group(1)}{part}.weight"
            split_where[pname] = (
                sh,
                dataclasses.replace(t, name=pname, shape=[t.shape[0], cnt], offset=t.offset + at * row_bytes),
            )
            at += cnt
    where = split_where

    # Inspect optional base_pack (for grafting dflash2 / mtp / vision byte-for-byte)
    base_mf: ModelFile | None = None
    base_meta: dict = {}
    base_has_mtp = False
    base_has_dflash2 = False
    base_has_vision = False
    if base_pack is not None and base_pack.is_file():
        base_mf = ModelFile(str(base_pack))
        base_meta = json.loads(base_mf.read("meta"))
        bsecs = set(base_mf.names())
        # Only graft MTP from base if base is NOT a --one-copy hc_fp8-only pack lacking mtp hc matrices
        base_has_dflash2 = "dflash2" in bsecs and bool(base_meta.get("dflash2"))
        base_has_vision = "vision/mmproj" in bsecs
        if {"mtp/dense", "mtp/dense.index", "mtp/experts"}.issubset(bsecs):
            mtp_idx_txt = base_mf.read("mtp/dense.index").decode("utf-8", errors="ignore")
            base_has_mtp = "attn_hyper_connection.input_mix_weight_down.weight" in mtp_idx_txt

    # Compute total estimated output bytes for smooth progress reporting
    total_est = shard1.stat().st_size + (shard2.stat().st_size if (shard2 is not None and shard2 != shard1) else 0)
    if s_ple is not None:
        total_est += ple_shard.stat().st_size
    if mmproj_path and mmproj_path.is_file() and not base_has_vision:
        total_est += mmproj_path.stat().st_size
    if base_has_dflash2:
        total_est += 550 * 1024 * 1024
    done_bytes = 0

    def _adv(n: int, stage: str) -> None:
        nonlocal done_bytes
        done_bytes += n
        _emit(min(done_bytes, total_est), total_est, stage)

    # ---- Step 2: Prepare output staged `.part` file ----
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_name(out_path.name + ".part")
    part_path.unlink(missing_ok=True)
    w = ModelWriter(str(part_path))
    ok = False
    try:
        # 2a. Tokenizer sections (extracted directly from already-parsed shard1 metadata!)
        _check_cancel()
        with tempfile.TemporaryDirectory() as ttmp:
            basalt_tok.extract_metadata(s1.metadata, Path(ttmp))
            for tp in sorted((Path(ttmp) / "tokenizer").iterdir()):
                if tp.is_file():
                    w.add_file(f"tokenizer/{tp.name}", str(tp))
        _emit(min(done_bytes, total_est), total_est, "Packing dense weights")

        # 2b. Convert the 20 BF16 attn_k / attn_v projections to Q8_0 (native_mmvq_supported),
        #     and apply optional BF16 / dense_i8 / PEFT-LoRA dense overrides!
        q8_overrides: dict[str, bytes] = {}
        float_overrides: dict[str, tuple[str, bytes]] = {}
        override_notes: list[str] = []

        for tname, (sh, t) in where.items():
            if NATIVE_PROJECTION_RE.match(tname) and t.type_name in FLOAT_TYPES:
                arr = dequant_tensor(raw_bytes(sh, t), t.type_name, t.type_id)
                q8_overrides[tname] = quant_q8_0(arr)

        if bf16_override_dir is not None or bf16_files is not None:
            _emit(min(done_bytes, total_est), total_est, "Splicing BF16 dense overrides")
            hf_idx = _index_safetensors_dir(bf16_override_dir, bf16_files)
            n_q8_ov = 0
            n_flt_ov = 0
            for tname, (sh, t) in where.items():
                if EXPERT_RE.match(tname) or tname == "per_layer_token_embd.weight":
                    continue
                m = re.match(r"^blk\.(\d+)\.(.+)$", tname)
                if not m:
                    continue
                layer_i, gsuf = int(m.group(1)), m.group(2)
                if gsuf in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
                    hf_name = f"model.language_model.layers.{layer_i}.{HF_INDEXER_QK}"
                    if hf_name not in hf_idx:
                        continue
                    _check_cancel()
                    full = _read_safetensors_f32(hf_idx[hf_name], np)
                    q_rows = int(kv.get("qwen4exp.indexer.head_count", 4)) * int(kv.get("qwen4exp.indexer.head_dim", 128))
                    arr = np.ascontiguousarray(full[:q_rows] if gsuf.startswith("indexer.q_") else full[q_rows:], dtype=np.float32)
                elif gsuf in GGUF_TO_HF_LAYER:
                    hf_suf, _kind, how = GGUF_TO_HF_LAYER[gsuf]
                    hf_name = f"model.language_model.layers.{layer_i}.{hf_suf}"
                    if hf_name not in hf_idx:
                        continue
                    _check_cancel()
                    arr = _read_safetensors_f32(hf_idx[hf_name], np)
                    arr = _apply_hf_transform(arr, how, v_heads=v_heads, k_heads=k_heads, head=S_sz, np=np)
                else:
                    continue
                if arr.size != math.prod(t.shape):
                    raise ValueError(f"BF16 override shape mismatch for {tname}: {arr.shape} vs {t.shape}")
                if NATIVE_PROJECTION_RE.match(tname):
                    q8_overrides[tname] = quant_q8_0(arr)
                    n_q8_ov += 1
                else:
                    dst_form = _form_of(tname) or t.type_name
                    if dst_form == "BF16":
                        blob = f32_to_bf16_u16(arr).tobytes()
                    elif dst_form == "F16":
                        blob = arr.astype("<f2").tobytes()
                    else:
                        dst_form = "F32"
                        blob = arr.astype("<f4").tobytes()
                    float_overrides[tname] = (dst_form, blob)
                    n_flt_ov += 1
            if not (n_q8_ov or n_flt_ov):
                raise ValueError("BF16 override has no tensors matching the ISTA model")
            source_name = bf16_override_dir.name if bf16_override_dir else "manifest"
            override_notes.append(f"bf16_override({source_name}: {n_q8_ov} q8 + {n_flt_ov} float)")

        if dense_i8_source_pack is not None and dense_i8_source_pack.is_file():
            _emit(min(done_bytes, total_est), total_est, "Importing 8-bit dense projections from Basalt pack")
            d8_mf = ModelFile(str(dense_i8_source_pack))
            d8_meta = json.loads(d8_mf.read("meta")).get("dense_i8") or {}
            n_d8 = 0
            for tname in where:
                if not NATIVE_PROJECTION_RE.match(tname):
                    continue
                if tname not in (d8_meta.get("tensors") or {}):
                    continue
                _check_cancel()
                w_f32 = _read_dense_i8_tensor(dense_i8_source_pack, d8_mf, d8_meta, tname, np)
                if w_f32 is not None:
                    q8_overrides[tname] = quant_q8_0(w_f32)
                    n_d8 += 1
            override_notes.append(f"dense_i8_source({dense_i8_source_pack.name}: {n_d8} q8)")

        elif lora_dir is not None or lora_files is not None:
            _emit(min(done_bytes, total_est), total_est, "Merging PEFT LoRA dense deltas")
            if lora_files is None:
                lora_files = {name: lora_dir / name for name in ("adapter_config.json", "adapter_model.safetensors")}
            if not {"adapter_config.json", "adapter_model.safetensors"} <= lora_files.keys():
                raise ValueError("LoRA adapter requires adapter_config.json and adapter_model.safetensors")
            acfg = json.loads(lora_files["adapter_config.json"].read_text(encoding="utf-8"))
            if not isinstance(acfg, dict) or not acfg:
                raise ValueError("Invalid LoRA adapter_config.json")
            lora_scale = float(acfg.get("lora_alpha", acfg.get("r", 1))) / max(1.0, float(acfg.get("r", 1)))
            lora_idx = _index_safetensors_dir(lora_dir, lora_files, adapter=True)
            n_lora = 0
            for stem, (ak, bk) in _lora_pairs(lora_idx).items():
                m = re.search(r"layers\.(\d+)\.(.+)$", stem)
                if not m or m.group(2) not in PEFT_MODULE_TO_GGUF:
                    raise ValueError(f"Unsupported LoRA tensor: {stem}")
                layer_i, mod = int(m.group(1)), m.group(2)
                gsuf, how = PEFT_MODULE_TO_GGUF[mod]
                tname = f"blk.{layer_i}.{gsuf}"
                if tname not in where:
                    raise ValueError(f"LoRA tensor has no corresponding base weight: {tname}")
                _check_cancel()
                sh, t = where[tname]
                ne0, ne1 = int(t.shape[0]), int(t.shape[1])
                base_w = dequant_tensor(raw_bytes(sh, t), t.type_name, t.type_id).reshape(ne1, ne0)
                la = _read_safetensors_f32(lora_idx[ak], np)
                lb = _read_safetensors_f32(lora_idx[bk], np)
                delta = (lb @ la) * np.float32(lora_scale)
                if how != "id":
                    delta = _apply_hf_transform(delta, how, v_heads=v_heads, k_heads=k_heads, head=S_sz, np=np)
                if delta.shape != base_w.shape:
                    raise ValueError(f"LoRA shape mismatch for {tname}: delta {delta.shape} vs base {base_w.shape}")
                q8_overrides[tname] = quant_q8_0(base_w + delta)
                n_lora += 1
            source_name = lora_dir.name if lora_dir else "manifest"
            override_notes.append(f"lora({source_name}: {n_lora} q8)")

        # 2c. Write `dense` pool & `dense.index` (and capture BF16 hyper-connection matrices for hc8)
        dense_rows: list[list[str]] = []
        hc_main_u16: dict[str, tuple[int, int, np.ndarray]] = {}
        conv_records: list[dict] = []

        def _dense_chunks():
            at = 0
            for tname, (sh, t) in where.items():
                if EXPERT_RE.match(tname) or tname == "per_layer_token_embd.weight":
                    continue
                ne0 = int(t.shape[0])
                ne1 = math.prod(int(d) for d in t.shape[1:]) if len(t.shape) > 1 else 0
                form = _form_of(tname)
                # Quantized projections (and our Q8_0 overrides) are served natively from `gguf`
                is_native = (tname in q8_overrides) or (t.type_name not in FLOAT_TYPES and form is None)
                if is_native:
                    dense_rows.append([tname, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
                    continue
                if tname in float_overrides:
                    dst_form, data = float_overrides[tname]
                    kind = DENSE_KIND[dst_form]
                    conv_records.append({"name": tname, "src_type": "BF16_OVERRIDE", "dst_type": dst_form})
                else:
                    raw = raw_bytes(sh, t)
                    if form is None or form == t.type_name:
                        kind = DENSE_KIND[t.type_name]
                        data = raw.tobytes()
                    elif form == "BF16":
                        vals = dequant_tensor(raw, t.type_name, t.type_id)
                        u16 = f32_to_bf16_u16(vals)
                        data = u16.tobytes()
                        kind = "4"
                        conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "BF16"})
                    elif form == "F16":
                        vals = dequant_tensor(raw, t.type_name, t.type_id)
                        data = vals.astype("<f2").tobytes()
                        kind = "5"
                        conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "F16"})
                    else:  # F32
                        vals = dequant_tensor(raw, t.type_name, t.type_id)
                        data = vals.astype("<f4").tobytes()
                        kind = "2"
                        conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "F32"})

                # Capture BF16 hyper-connection matrices in memory for `hc8`
                if kind == "4" and (".hc_" in tname or tname in ("output_hc_down.weight", "output_hc_up.weight")):
                    hc_main_u16[tname] = (ne1, ne0, np.frombuffer(data, dtype="<u2").reshape(ne1, ne0).copy())

                dense_rows.append([tname, "0", kind, str(at), str(len(data)), "0", str(len(data)), str(ne0), str(ne1),
                                   "0", "0", "1"] + ["0"] * 7)
                pad = -len(data) % DENSE_ALIGN
                yield data + (b"\x00" * pad if pad else b"")
                at += len(data) + pad
                _adv(len(data), "Packing dense weights")

        _check_cancel()
        w.add_chunks("dense", _dense_chunks())
        dst_at = 0
        for row in dense_rows:
            row[5] = str(dst_at)
            dst_at += ((int(row[6]) + DENSE_ALIGN - 1) // DENSE_ALIGN) * DENSE_ALIGN
        idx_lines = ["# dense index v3\n", f"# align {DENSE_ALIGN} pool {dst_at} tensors {len(dense_rows)}\n"]
        idx_lines.extend(" ".join(r) + "\n" for r in dense_rows)
        w.add_bytes("dense.index", "".join(idx_lines).encode("utf-8"))

        # 2d. Write `experts` + `experts.layout` (100% bit-identical ISTA GSQ-RCO blobs!)
        _check_cancel()
        n_layers = int(kv["qwen4exp.block_count"])
        n_expert = int(kv["qwen4exp.expert_count"])
        exp_layout: list[tuple[int, int, int, int, int, list[str], int]] = []
        exp_off = 0
        for layer in range(n_layers):
            names = [f"blk.{layer}.ffn_{r}_exps.weight" for r in ("gate", "up", "down")]
            ts = [where[n][1] for n in names]
            per = [t.expected_bytes() // n_expert for t in ts]
            blob = sum(per)
            exp_layout.append((layer, ts[0].type_id, ts[2].type_id, exp_off, blob, names, ts[1].type_id))
            exp_off += blob * n_expert

        def _expert_chunks():
            group = 32
            for layer, _, _, _, _, names, _ in exp_layout:
                _check_cancel()
                arrays = [raw_bytes(*where[n]).reshape(n_expert, -1) for n in names]
                for s in range(0, n_expert, group):
                    chunk = np.concatenate([a[s:s + group] for a in arrays], axis=1).tobytes()
                    _adv(len(chunk), f"Packing ISTA experts (layer {layer + 1}/{n_layers})")
                    yield chunk

        w.add_chunks("experts", _expert_chunks())
        mixed = any(gt != ut for _, gt, _, _, _, _, ut in exp_layout)
        if not mixed:
            el_txt = f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {exp_off})\n" + "".join(
                f"{l} {gt} {dt} {off} {blob}\n" for l, gt, dt, off, blob, _, _ in exp_layout
            )
        else:
            el_txt = f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {n_expert}, total {exp_off})\n" + "".join(
                f"{l} {gt} {dt} {off} {blob} {ut}\n" for l, gt, dt, off, blob, _, ut in exp_layout
            )
        w.add_bytes("experts.layout", el_txt.encode("utf-8"))

        # 2e. Write `gguf` section (all non-expert tensors including Q8_0 PLE & Q8_0 / float overrides)
        _check_cancel()
        all_shards = list(shards) + ([s_ple] if s_ple is not None else [])
        shard_order = {sh.path: idx for idx, sh in enumerate(all_shards)}
        gguf_list: list[tuple[str, GgufShard, GgufTensor]] = [
            (tname, sh, t) for tname, (sh, t) in where.items() if not EXPERT_RE.match(tname)
        ]
        gguf_list.sort(key=lambda item: (shard_order.get(item[1].path, 99), item[2].offset))
        parts = []
        for tname, sh, t in gguf_list:
            if tname in q8_overrides:
                parts.append(q8_overrides[tname])
            elif tname in float_overrides:
                parts.append(float_overrides[tname][1])
            else:
                parts.append((str(sh.path), sh.data_start + t.offset, t.expected_bytes()))
        _emit(min(done_bytes, total_est), total_est, "Copying Q8_0 PLE & dense tensors")
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        tensor_meta: dict[str, dict] = {}
        for (tname, sh, t), off in zip(gguf_list, offs):
            if tname in q8_overrides:
                nb = len(q8_overrides[tname])
                tensor_meta[tname] = {"type": "Q8_0", "type_id": 8, "shape": [int(d) for d in t.shape], "bytes": nb, "offset": off}
                conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "Q8_0"})
            elif tname in float_overrides:
                dst_form, blob = float_overrides[tname]
                nb = len(blob)
                tensor_meta[tname] = {
                    "type": dst_form,
                    "type_id": GGML_NAME_TO_ID[dst_form],
                    "shape": [int(d) for d in t.shape],
                    "bytes": nb,
                    "offset": off,
                }
            else:
                nb = t.expected_bytes()
                tensor_meta[tname] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape], "bytes": nb, "offset": off}
            _adv(nb, "Copying Q8_0 PLE & dense tensors")

        # 2f. Vision, DFlash-2, and Dec-7 MTP sections
        _check_cancel()
        hc_mtp_u16: list[tuple[str, int, int, np.ndarray]] = []
        meta_mtp: dict | None = None
        meta_dflash2: dict | None = None
        meta_vision: dict | None = None
        copied_sections: list[str] = []

        if base_mf is not None:
            _emit(min(done_bytes, total_est), total_est, "Grafting drafters & vision from base Basalt pack")
            for sec in base_mf.names():
                if sec == "vision/text_vocab":
                    continue
                take = (
                    (sec == "dflash2" and base_has_dflash2)
                    or (sec.startswith("vision/") and base_has_vision)
                    or (sec.startswith("mtp/") and (base_has_mtp or sec == "mtp/draft_vocab"))
                )
                if take:
                    soff, ssz = base_mf.section(sec)
                    w.add_file(sec, str(base_pack), soff, ssz)
                    copied_sections.append(sec)
            if base_has_vision:
                w.add_bytes("vision/text_vocab", _vocab_only_gguf(shard1))
                meta_vision = base_meta.get("vision")
            if base_has_dflash2:
                meta_dflash2 = base_meta.get("dflash2")
            if base_has_mtp:
                meta_mtp = base_meta.get("mtp")
                # Read MTP hyper-connection matrices from base_mf for `hc8`
                mtp_idx_text = base_mf.read("mtp/dense.index").decode("utf-8")
                mtp_off, _ = base_mf.section("mtp/dense")
                with base_pack.open("rb") as bfh:
                    for line in mtp_idx_text.splitlines():
                        f = line.split()
                        if len(f) == 6 and f[1] == "bf16" and "hyper_connection" in f[0]:
                            bfh.seek(mtp_off + int(f[4]))
                            rows, cols = int(f[2]), int(f[3])
                            u16 = np.frombuffer(bfh.read(int(f[5])), dtype="<u2").reshape(rows, cols).copy()
                            hc_mtp_u16.append((f"mtp.{f[0]}", rows, cols, u16))

        # Standalone Vision from mmproj GGUF if not grafted from base
        if not base_has_vision and mmproj_path is not None and mmproj_path.is_file():
            _emit(min(done_bytes, total_est), total_est, "Packing vision projector")
            w.add_file("vision/mmproj", str(mmproj_path))
            w.add_bytes("vision/text_vocab", _vocab_only_gguf(shard1))
            meta_vision = {
                "mmproj": "vision/mmproj",
                "mmproj_bytes": mmproj_path.stat().st_size,
                "extra": ["vision/text_vocab"],
                "from": mmproj_path.name,
            }

        # Standalone Dec-7 MTP extracted directly from blk.40 of the ISTA GGUF when not grafted!
        if not base_has_mtp and mtp_tensors:
            _check_cancel()
            _emit(min(done_bytes, total_est), total_est, "Extracting Dec-7 MTP drafter from blk.40")
            mtp_blk = min(mtp_block_ids)

            def _m_arr(suffix: str) -> np.ndarray:
                sh, t = mtp_tensors[f"blk.{mtp_blk}.{suffix}"]
                vals = dequant_tensor(raw_bytes(sh, t), t.type_name)
                if len(t.shape) == 2:
                    return vals.reshape(int(t.shape[1]), int(t.shape[0]))
                return vals.reshape(-1)

            eh = _m_arr("nextn.eh_proj.weight")  # (2048, 4096)
            hc_a_di = _m_arr("hc_attn_down_inject.weight")  # (260, 8192)
            hc_f_di = _m_arr("hc_ffn_down_inject.weight")   # (260, 8192)
            idx_qk = np.vstack([_m_arr("indexer.q_proj.weight"), _m_arr("indexer.k_proj.weight")])  # (640, 2048)

            mtp_spec: list[tuple[str, str, np.ndarray]] = [
                ("fc_embedding.weight", "q8_0", eh[:, :2048]),
                ("fc_hidden.weight", "q8_0", eh[:, 2048:]),
                ("hyper_connection_mixer.hc_norm.weight", "f32", _m_arr("nextn.hc_head_norm.weight")),
                ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", _m_arr("nextn.hc_head_down.weight")),
                ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", _m_arr("nextn.hc_head_up.weight")),
                ("attn_hyper_connection.block_inject_weight.weight", "bf16", hc_a_di[256:260]),
                ("attn_hyper_connection.hc_norm.weight", "f32", _m_arr("hc_attn_norm.weight")),
                ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", hc_a_di[:256]),
                ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", _m_arr("hc_attn_up.weight")),
                ("mlp.gate.weight", "bf16", _m_arr("ffn_gate_inp.weight")),
                ("mlp.shared_expert.down_proj.weight", "q8_0", _m_arr("ffn_down_shexp.weight")),
                ("mlp.shared_expert.gate_proj.weight", "q8_0", _m_arr("ffn_gate_shexp.weight")),
                ("mlp.shared_expert.up_proj.weight", "q8_0", _m_arr("ffn_up_shexp.weight")),
                ("mlp.shared_expert_gate.weight", "bf16", _m_arr("ffn_gate_inp_shexp.weight").reshape(1, -1)),
                ("mlp_hyper_connection.block_inject_weight.weight", "bf16", hc_f_di[256:260]),
                ("mlp_hyper_connection.hc_norm.weight", "f32", _m_arr("hc_ffn_norm.weight")),
                ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", hc_f_di[:256]),
                ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", _m_arr("hc_ffn_up.weight")),
                ("self_attn.indexer.index_qk_proj.weight", "q8_0", idx_qk),
                ("self_attn.indexer.k_layernorm.weight", "f32", _m_arr("indexer.k_norm.weight")),
                ("self_attn.indexer.q_layernorm.weight", "f32", _m_arr("indexer.q_norm.weight")),
                ("self_attn.k_norm.weight", "f32", _m_arr("attn_k_norm.weight")),
                ("self_attn.k_proj.weight", "q8_0", _m_arr("attn_k.weight")),
                ("self_attn.o_proj.weight", "q8_0", _m_arr("attn_output.weight")),
                ("self_attn.q_norm.weight", "f32", _m_arr("attn_q_norm.weight")),
                ("self_attn.q_proj.weight", "q8_0", _m_arr("attn_q.weight")),
                ("self_attn.v_proj.weight", "q8_0", _m_arr("attn_v.weight")),
                ("pre_fc_norm_embedding.weight", "f32", _m_arr("nextn.enorm.weight")),
                ("pre_fc_norm_hidden.weight", "f32", _m_arr("nextn.hnorm.weight")),
            ]
            mtp_buf = bytearray()
            mtp_idx_lines: list[str] = []
            for mname, mkind, marr in mtp_spec:
                if marr.ndim == 1:
                    rows, cols = 1, int(marr.size)
                else:
                    rows, cols = int(marr.shape[0]), int(marr.shape[1])
                if mkind == "q8_0":
                    blob = quant_q8_0(marr)
                elif mkind == "bf16":
                    u16 = f32_to_bf16_u16(marr).reshape(rows, cols)
                    blob = u16.tobytes()
                    if "hyper_connection" in mname:
                        hc_mtp_u16.append((f"mtp.{mname}", rows, cols, u16))
                else:
                    blob = np.asarray(marr, dtype="<f4").tobytes()
                off = len(mtp_buf)
                mtp_idx_lines.append(f"{mname} {mkind} {rows} {cols} {off} {len(blob)}\n")
                mtp_buf += blob
                pad = -len(blob) % 256
                if pad:
                    mtp_buf += b"\x00" * pad
            w.add_bytes("mtp/dense", bytes(mtp_buf))
            w.add_bytes("mtp/dense.index", "".join(mtp_idx_lines).encode("utf-8"))

            # Quantize the 256 blk.40 MTP experts (Q4_K -> Basalt planar Q2_0 blobs)
            def _mtp_exp_chunks():
                sh_g, tg = mtp_tensors[f"blk.{mtp_blk}.ffn_gate_exps.weight"]
                sh_u, tu = mtp_tensors[f"blk.{mtp_blk}.ffn_up_exps.weight"]
                sh_d, td = mtp_tensors[f"blk.{mtp_blk}.ffn_down_exps.weight"]
                h_dim, ff_dim = int(tg.shape[0]), int(tg.shape[1])
                g_all = raw_bytes(sh_g, tg).reshape(n_expert, -1)
                u_all = raw_bytes(sh_u, tu).reshape(n_expert, -1)
                d_all = raw_bytes(sh_d, td).reshape(n_expert, -1)
                for e in range(n_expert):
                    _check_cancel()
                    g_f = dequant_tensor(g_all[e], tg.type_name)
                    u_f = dequant_tensor(u_all[e], tu.type_name)
                    d_f = dequant_tensor(d_all[e], td.type_name)
                    yield mtp_q2_0_blob(g_f, u_f, d_f, h_dim, ff_dim)
                    if (e + 1) % 32 == 0:
                        _emit(min(done_bytes, total_est), total_est, f"Quantizing Dec-7 MTP experts ({e + 1}/{n_expert})")

            w.add_chunks("mtp/experts", _mtp_exp_chunks())
            dv_file = basalt_root / "data/draft-vocab/qwen4-mtp.txt"
            has_dv = "mtp/draft_vocab" in copied_sections
            if not has_dv and dv_file.is_file():
                ids = [int(tok) for ln in dv_file.read_text(encoding="utf-8").splitlines()
                       if ln.strip() and not ln.lstrip().startswith("#") for tok in ln.split()]
                w.add_bytes("mtp/draft_vocab", np.array(ids, dtype="<i4").tobytes())
                has_dv = True
            meta_mtp = {"expert_format": "q2_0", "draft_vocab": has_dv, "dense": {"tuning": None}, "from": f"{shard1.name} blk.{mtp_blk}"}

        # Standalone DFlash-2 attachment if dflash2_dir is provided and not grafted from base
        if not base_has_dflash2 and dflash2_dir is not None and (dflash2_dir / "model.safetensors").is_file():
            _check_cancel()
            _emit(min(done_bytes, total_est), total_est, "Packing DFlash-2 drafter")
            df_cfg = json.loads((dflash2_dir / "config.json").read_text(encoding="utf-8"))
            st_path = dflash2_dir / "model.safetensors"
            with st_path.open("rb") as sfh:
                hlen = struct.unpack("<Q", sfh.read(8))[0]
                st_hdr = json.loads(sfh.read(hlen).decode("utf-8"))
                st_data_off = 8 + hlen
            dc = df_cfg.get("dflash_config") or {}
            q8_sufs = ("fc.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                       "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
            df_buf = bytearray()
            df_tensors: dict[str, dict] = {}
            st_mm = np.memmap(st_path, dtype=np.uint8, mode="r")
            for k in sorted(st_hdr):
                if k == "__metadata__":
                    continue
                info = st_hdr[k]
                a, b = info["data_offsets"]
                shape = list(info["shape"])
                raw_u16 = np.asarray(st_mm[st_data_off + a: st_data_off + b]).view("<u2")
                if len(shape) == 2 and k.endswith(q8_sufs) and shape[1] % 32 == 0:
                    blob = quant_q8_0(bf16_to_f32(raw_u16).reshape(shape))
                    kind = "Q8_0"
                else:
                    blob = raw_u16.tobytes()
                    kind = "BF16"
                pad = -len(df_buf) % 256
                if pad:
                    df_buf += b"\x00" * pad
                off = len(df_buf)
                df_buf += blob
                df_tensors[k] = {"type": kind, "shape": shape, "offset": off, "bytes": len(blob)}
            w.add_bytes("dflash2", bytes(df_buf))
            if "mtp/draft_vocab" not in copied_sections and not (not base_has_mtp and mtp_tensors):
                dv_file = basalt_root / "data/draft-vocab/qwen4-mtp.txt"
                if dv_file.is_file():
                    ids = [int(tok) for ln in dv_file.read_text(encoding="utf-8").splitlines()
                           if ln.strip() and not ln.lstrip().startswith("#") for tok in ln.split()]
                    w.add_bytes("mtp/draft_vocab", np.array(ids, dtype="<i4").tobytes())
            rope = df_cfg.get("rope_scaling") or df_cfg.get("rope_parameters") or {}
            meta_dflash2 = {
                "format": 1, "section": "dflash2", "bytes": len(df_buf),
                "layers": int(df_cfg["num_hidden_layers"]),
                "heads": int(df_cfg["num_attention_heads"]),
                "kv_heads": int(df_cfg["num_key_value_heads"]),
                "head_dim": int(df_cfg["head_dim"]),
                "ff": int(df_cfg["intermediate_size"]),
                "eps": float(df_cfg["rms_norm_eps"]),
                "rope_theta": float(df_cfg.get("rope_theta") or rope.get("rope_theta") or 1e7),
                "block": int(df_cfg.get("block_size") or dc.get("block_size") or 8),
                "mask_token_id": int(dc["mask_token_id"]),
                "target_layers": list(dc["target_layer_ids"]),
                "window": int(dc.get("sliding_window") or df_cfg.get("sliding_window") or 0),
                "causal": bool(dc.get("is_causal", True)),
                "conv_group": int(dc.get("conv_group_size") or 1),
                "rank": int(dc.get("candidate_selector_rank") or 128),
                "top_k": int(dc.get("candidate_selector_top_k") or 16),
                "tensors": df_tensors,
            }

        # 2g. Write `hc8` (8-bit hyper-connection copies for all main layers + MTP!)
        _check_cancel()
        _emit(min(done_bytes, total_est), total_est, "Quantizing hyper-connections (hc8)")
        hc_copies: list[tuple[str, int, int, bytes]] = []
        main_hc_names = [
            f"blk.{l}.hc_{p}_{k}.weight"
            for l in range(n_layers) for p in ("attn", "ffn") for k in ("down", "up", "inject")
        ] + ["output_hc_down.weight", "output_hc_up.weight"]
        for cname in main_hc_names:
            if cname in hc_main_u16:
                rows, cols, u16 = hc_main_u16[cname]
                hc_copies.append((cname, rows, cols, hc8_quantize(u16)))
        for cname, rows, cols, u16 in hc_mtp_u16:
            hc_copies.append((cname, rows, cols, hc8_quantize(u16)))
        w.add_bytes("hc8", hc8_table(hc_copies))

        # 2h. Write `meta` JSON and close container
        sources_list = [{"file": shard1.name, "bytes": shard1.stat().st_size}]
        if shard2 is not None and shard2 != shard1:
            sources_list.append({"file": shard2.name, "bytes": shard2.stat().st_size})
        if s_ple is not None:
            sources_list.append({"file": ple_shard.name, "bytes": ple_shard.stat().st_size})
        meta: dict = {
            "format": "basalt",
            "version": BASALT_VERSION,
            "name": name,
            "converter": "ai-station-basalt-ista",
            "gguf_kv": kv,
            "tensors": tensor_meta,
            "conversions": {"tensors": conv_records},
            "sources": sources_list,
            "license": {"name": "Apache License 2.0", "text": "Apache-2.0 (Qwen/Qwen4-35B-A3B)"},
        }
        if override_notes:
            meta["overrides"] = override_notes
        if meta_mtp is not None:
            meta["mtp"] = meta_mtp
        if meta_dflash2 is not None:
            meta["dflash2"] = meta_dflash2
        if meta_vision is not None:
            meta["vision"] = meta_vision
        if base_pack is not None and copied_sections:
            meta["sections_from"] = {"file": base_pack.name, "sections": copied_sections}

        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        # Release memmaps before rename / cleanup on Windows
        mmaps.clear()
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            part_path.unlink(missing_ok=True)

    os.replace(part_path, out_path)
    _emit(total_est, total_est, "Ready")
    return out_path


def splice_bf16_into_basalt_pack(
    base_pack: Path,
    bf16_dir: Path | None,
    out_path: Path,
    *,
    name: str,
    basalt_root: Path,
    bf16_files: dict[str, Path] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Splice BF16 attention/dense weights from `bf16_dir` onto an existing calibrated `--one-copy` NVFP4 `.basalt` pack.

    Preserves calibrated GPTQ NVFP4 routed experts, IQ4_NL PLE, int8 head, FP8 hyper-connections,
    Dec-7 MTP, DFlash-2, vision tower, and tokenizer byte-for-byte while re-quantizing all present
    main-layer dense projections (`dense_i8`) and small float tensors (`dense`) from BF16 using
    Basalt's exact GDN head permutation and symmetric per-row int8 quantization.
    """
    import numpy as np

    tools_dir = basalt_root / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    from model_file import ModelFile, ModelWriter

    def _emit(done: int, total: int, stage: str) -> None:
        if progress_cb:
            progress_cb(done, total, stage)

    def _check_cancel() -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("Splice cancelled")

    def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        lsb = (u >> 16) & np.uint32(1)
        return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype("<u2")

    _emit(0, 100, "Reading base Basalt pack & BF16 shard headers")
    mf = ModelFile(str(base_pack))
    secs = set(mf.names())
    if "dense_i8" not in secs or "dense" not in secs or "dense.index" not in secs:
        raise ValueError(f"{base_pack.name}: expected --one-copy NVFP4 pack with dense_i8, dense, and dense.index")
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    S_sz = int(kv.get("qwen4exp.ssm.state_size", 128))
    k_heads = int(kv.get("qwen4exp.ssm.group_count", 16))
    v_heads = int(kv.get("qwen4exp.ssm.time_step_rank", 32))

    hf_idx = _index_safetensors_dir(bf16_dir, bf16_files)
    matched = set()

    def _resolve_hf_tensor(tname: str) -> np.ndarray | None:
        m = re.match(r"^blk\.(\d+)\.(.+)$", tname)
        if not m:
            return None
        layer_i, gsuf = int(m.group(1)), m.group(2)
        if gsuf in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
            hf_name = f"model.language_model.layers.{layer_i}.{HF_INDEXER_QK}"
            if hf_name not in hf_idx:
                return None
            matched.add(hf_name)
            full = _read_safetensors_f32(hf_idx[hf_name], np)
            q_rows = int(kv.get("qwen4exp.indexer.head_count", 4)) * int(kv.get("qwen4exp.indexer.head_dim", 128))
            return np.ascontiguousarray(full[:q_rows] if gsuf.startswith("indexer.q_") else full[q_rows:], dtype=np.float32)
        if gsuf not in GGUF_TO_HF_LAYER:
            return None
        hf_suf, _kind, how = GGUF_TO_HF_LAYER[gsuf]
        hf_name = f"model.language_model.layers.{layer_i}.{hf_suf}"
        if hf_name not in hf_idx:
            return None
        matched.add(hf_name)
        arr = _read_safetensors_f32(hf_idx[hf_name], np)
        return _apply_hf_transform(arr, how, v_heads=v_heads, k_heads=k_heads, head=S_sz, np=np)

    total_est = base_pack.stat().st_size
    done_bytes = 0

    def _adv(n: int, stage: str) -> None:
        nonlocal done_bytes
        done_bytes += n
        _emit(min(done_bytes, total_est), total_est, stage)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_name(out_path.name + ".part")
    part_path.unlink(missing_ok=True)
    w = ModelWriter(str(part_path))
    ok = False
    try:
        # 1. Copy every untouched section byte-for-byte (experts, gguf/PLE, head_i8, hc_fp8, mtp, dflash2, vision, tokenizer)
        for sec in mf.names():
            if sec in ("dense", "dense_i8", "meta"):
                continue
            _check_cancel()
            soff, ssz = mf.section(sec)
            w.add_file(sec, str(base_pack), soff, ssz)
            _adv(ssz, f"Copying {sec}")

        # 2. Rebuild `dense` pool with any modified small float tensors patched in-place (preserving exact dense.index layout)
        _check_cancel()
        _emit(min(done_bytes, total_est), total_est, "Splicing float dense tensors")
        dense_off, dense_sz = mf.section("dense")
        dense_buf = bytearray(mf.read("dense"))
        dense_idx_lines = mf.read("dense.index").decode("utf-8").splitlines()
        dense_patched = 0
        for ln in dense_idx_lines:
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 9:
                continue
            tname = parts[0]
            kind = parts[2]
            src_off = int(parts[3])
            src_sz = int(parts[4])
            if src_sz <= 0 or kind not in ("2", "4", "5"):
                continue
            arr = _resolve_hf_tensor(tname)
            if arr is None:
                continue
            if kind == "4":
                blob = f32_to_bf16_u16(arr).tobytes()
            elif kind == "5":
                blob = arr.astype("<f2").tobytes()
            else:
                blob = arr.astype("<f4").tobytes()
            if len(blob) != src_sz:
                raise ValueError(f"{tname}: dense byte mismatch ({len(blob)} != {src_sz})")
            if dense_buf[src_off:src_off + src_sz] != blob:
                dense_buf[src_off:src_off + src_sz] = blob
                dense_patched += 1
        w.add_bytes("dense", bytes(dense_buf))
        _adv(dense_sz, "Splicing float dense tensors")

        # 3. Stream rebuilt `dense_i8` (preserving exact tensor offsets/scales_offset/alignment!)
        _check_cancel()
        d8_meta = json.loads(json.dumps(meta["dense_i8"]))
        d8_sec_off, d8_sec_sz = mf.section("dense_i8")
        d8_scale = str(d8_meta.get("scale") or "fp32").lower()
        d8_align = int(d8_meta.get("align") or I8_ALIGN)
        d8_scale_bytes = 2 if d8_scale == "fp16" else 4
        d8_scale_dt = "<f2" if d8_scale == "fp16" else "<f4"
        d8_items = sorted(d8_meta["tensors"].items(), key=lambda kv_item: int(kv_item[1]["offset"]))
        d8_patched = 0

        def _d8_chunks():
            nonlocal d8_patched
            at = 0
            with base_pack.open("rb") as bfh:
                for idx_i, (tname, rec) in enumerate(d8_items):
                    _check_cancel()
                    off = int(rec["offset"])
                    k = int(rec["in"])
                    n = int(rec["out"])
                    soff = int(rec["scales_offset"])
                    end = soff + d8_scale_bytes * n
                    end_aligned = end + ((-end) % d8_align)
                    if off != at:
                        raise ValueError(f"dense_i8 layout gap before {tname}: expected {at}, got {off}")
                    bfh.seek(d8_sec_off + off)
                    orig_chunk = bfh.read(end_aligned - off)
                    arr = _resolve_hf_tensor(tname)
                    if arr is None:
                        yield orig_chunk
                    else:
                        if arr.shape != (n, k):
                            raise ValueError(f"dense_i8 {tname}: shape {arr.shape} != ({n}, {k})")
                        q, sq = _i8_quantize_rows(arr, d8_scale, np)
                        pad1 = soff - off - (n * k)
                        sc_bytes = np.ascontiguousarray(sq, dtype=d8_scale_dt).tobytes()
                        pad2 = end_aligned - end
                        new_chunk = q.tobytes() + (b"\x00" * pad1) + sc_bytes + (b"\x00" * pad2)
                        rec["scales_zero"] = int((sq == 0).sum())
                        if new_chunk != orig_chunk:
                            d8_patched += 1
                        yield new_chunk
                    at = end_aligned
                    if (idx_i + 1) % 20 == 0 or idx_i + 1 == len(d8_items):
                        _adv(end_aligned - off, f"Quantizing dense_i8 ({idx_i + 1}/{len(d8_items)})")
            if at != d8_sec_sz:
                raise ValueError(f"dense_i8 total size mismatch: wrote {at}, expected {d8_sec_sz}")

        w.add_chunks("dense_i8", _d8_chunks())
        if not matched:
            raise ValueError("BF16 override has no tensors matching the base NVFP4 pack")

        # 4. Write updated `meta`
        meta["name"] = name
        meta["converter"] = "ai-station-basalt-bf16-splice"
        meta["dense_i8"] = d8_meta
        meta["splice"] = {
            "base_pack": base_pack.name,
            "bf16_dir": bf16_dir.name if bf16_dir else "manifest",
            "dense_i8_modified": d8_patched,
            "dense_float_modified": dense_patched,
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            part_path.unlink(missing_ok=True)

    os.replace(part_path, out_path)
    _emit(total_est, total_est, f"Ready ({d8_patched} dense_i8 + {dense_patched} float tensors spliced)")
    return out_path


def convert_via_basalt_python(
    py_exe: Path,
    vendor_dir: Path | None,
    basalt_root: Path,
    shard1: Path,
    shard2: Path | None,
    out_path: Path,
    *,
    name: str,
    script_path: Path | None = None,
    base_pack: Path | None = None,
    mmproj_path: Path | None = None,
    dflash2_dir: Path | None = None,
    ple_shard: Path | None = None,
    bf16_override_dir: Path | None = None,
    bf16_files: dict[str, Path] | None = None,
    dense_i8_source_pack: Path | None = None,
    lora_dir: Path | None = None,
    lora_files: dict[str, Path] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Invoke this module under Basalt's Python 3.14 + vendor/ numpy with streaming progress & cancel support."""
    script = (script_path or Path(__file__)).resolve()
    cmd = [
        "--shard1", str(shard1),
        "--name", name,
        "--basalt-root", str(basalt_root),
    ]
    if shard2 is not None and shard2 != shard1:
        cmd.extend(["--shard2", str(shard2)])
    if vendor_dir is not None and vendor_dir.is_dir():
        cmd.extend(["--vendor-dir", str(vendor_dir)])
    if base_pack is not None and base_pack.is_file():
        cmd.extend(["--base-pack", str(base_pack)])
    if mmproj_path is not None and mmproj_path.is_file():
        cmd.extend(["--mmproj", str(mmproj_path)])
    if dflash2_dir is not None and dflash2_dir.is_dir():
        cmd.extend(["--dflash2-dir", str(dflash2_dir)])
    if ple_shard is not None and ple_shard.is_file():
        cmd.extend(["--ple-shard", str(ple_shard)])
    if bf16_override_dir is not None:
        cmd.extend(["--bf16-override-dir", str(bf16_override_dir)])
    if bf16_files is not None:
        cmd.extend(["--bf16-files", json.dumps({name: str(path) for name, path in bf16_files.items()})])
    if dense_i8_source_pack is not None and dense_i8_source_pack.is_file():
        cmd.extend(["--dense-i8-source-pack", str(dense_i8_source_pack)])
    if lora_dir is not None:
        cmd.extend(["--lora-dir", str(lora_dir)])
    if lora_files is not None:
        cmd.extend(["--lora-files", json.dumps({name: str(path) for name, path in lora_files.items()})])

    return _run_basalt_subprocess(
        py_exe, script, cmd,
        out_path,
        required_sections=REQUIRED_SECTIONS,
        err_prefix="ISTA -> Basalt pack conversion failed",
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        log_cb=log_cb,
    )


def splice_via_basalt_python(
    py_exe: Path,
    vendor_dir: Path | None,
    basalt_root: Path,
    base_pack: Path,
    bf16_dir: Path | None,
    out_path: Path,
    *,
    name: str,
    script_path: Path | None = None,
    bf16_files: dict[str, Path] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Invoke BF16 -> NVFP4 pack splice under Basalt's bundled Python + NumPy."""
    script = (script_path or Path(__file__)).resolve()
    cmd = [
        "--mode", "splice-nvfp4",
        "--base-pack", str(base_pack),
        "--name", name,
        "--basalt-root", str(basalt_root),
    ]
    if vendor_dir is not None and vendor_dir.is_dir():
        cmd.extend(["--vendor-dir", str(vendor_dir)])
    if bf16_dir is not None:
        cmd.extend(["--bf16-override-dir", str(bf16_dir)])
    if bf16_files is not None:
        cmd.extend(["--bf16-files", json.dumps({name: str(path) for name, path in bf16_files.items()})])
    return _run_basalt_subprocess(
        py_exe, script, cmd,
        out_path,
        required_sections=REQUIRED_NVFP4_SECTIONS,
        err_prefix="BF16 -> Basalt NVFP4 splice failed",
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        log_cb=log_cb,
    )


def _run_basalt_subprocess(
    py_exe: Path,
    script: Path,
    args: list[str],
    out_path: Path,
    *,
    required_sections: frozenset[str],
    err_prefix: str,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    with owned_build_stage(out_path.parent) as output:
        staged = output / "model.basalt"
        cmd = [str(py_exe), "-I", "-B", "-u", str(Path(__file__).with_suffix(".py").resolve()),
               "--stage-worker", str(output.parent), str(script), *args, "--out", str(staged)]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        last_lines: list[str] = []
        last_stage = ""
        with watch_conversion(proc, cancel_event):
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Conversion cancelled")
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("{") and line.endswith("}"):
                    try:
                        ev = json.loads(line)
                        if "done" in ev and "total" in ev:
                            if progress_cb:
                                progress_cb(int(ev["done"]), max(1, int(ev["total"])))
                            st = str(ev.get("stage") or "")
                            if st and st != last_stage:
                                last_stage = st
                                if log_cb:
                                    log_cb(f"[basalt-convert] {st}")
                            continue
                    except ValueError:
                        pass
                last_lines.append(line)
                if len(last_lines) > 20:
                    last_lines.pop(0)
                if log_cb:
                    log_cb(f"[basalt-convert] {line}")
            rc = proc.wait()
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Conversion cancelled")
        if rc != 0 or not verify_pack_header(staged, required_sections=required_sections):
            tail = " | ".join(last_lines[-5:]) if last_lines else f"exit code {rc}"
            raise RuntimeError(f"{err_prefix}: {tail}")
        move_no_replace(staged, out_path)
        return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert ISTA GSQ-RCO Qwen4 GGUF or splice BF16 dense weights into Basalt 0.7.3 pack")
    ap.add_argument("--mode", default="ista", choices=("ista", "splice-nvfp4"))
    ap.add_argument("--shard1", default="")
    ap.add_argument("--shard2", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--basalt-root", required=True)
    ap.add_argument("--vendor-dir", default="")
    ap.add_argument("--base-pack", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--dflash2-dir", default="")
    ap.add_argument("--ple-shard", default="")
    ap.add_argument("--bf16-override-dir", default="")
    ap.add_argument("--bf16-files", type=json.loads)
    ap.add_argument("--dense-i8-source-pack", default="")
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--lora-files", type=json.loads)
    args = ap.parse_args(argv)
    bf16_dir = Path(args.bf16_override_dir) if args.bf16_override_dir else None
    bf16_files = {name: Path(path) for name, path in args.bf16_files.items()} if args.bf16_files is not None else None
    lora_files = {name: Path(path) for name, path in args.lora_files.items()} if args.lora_files is not None else None

    if args.vendor_dir and os.path.isdir(args.vendor_dir):
        sys.path.insert(0, args.vendor_dir)

    last_emit = [0.0]

    def _prog(done: int, total: int, stage: str) -> None:
        now = time.monotonic()
        if done >= total or now - last_emit[0] >= 0.25:
            last_emit[0] = now
            print(json.dumps({"done": done, "total": total, "stage": stage}), flush=True)

    if args.mode == "splice-nvfp4":
        if not args.base_pack or (bf16_dir is None and bf16_files is None):
            ap.error("--mode splice-nvfp4 requires --base-pack and --bf16-override-dir or --bf16-files")
        splice_bf16_into_basalt_pack(
            Path(args.base_pack),
            bf16_dir,
            Path(args.out),
            name=args.name,
            basalt_root=Path(args.basalt_root),
            bf16_files=bf16_files,
            progress_cb=_prog,
        )
        return 0

    if not args.shard1:
        ap.error("--mode ista requires --shard1")
    convert_ista_to_basalt(
        Path(args.shard1),
        Path(args.shard2) if args.shard2 else None,
        Path(args.out),
        name=args.name,
        basalt_root=Path(args.basalt_root),
        base_pack=Path(args.base_pack) if args.base_pack else None,
        mmproj_path=Path(args.mmproj) if args.mmproj else None,
        dflash2_dir=Path(args.dflash2_dir) if args.dflash2_dir else None,
        ple_shard=Path(args.ple_shard) if args.ple_shard else None,
        bf16_override_dir=bf16_dir,
        bf16_files=bf16_files,
        dense_i8_source_pack=Path(args.dense_i8_source_pack) if args.dense_i8_source_pack else None,
        lora_dir=Path(args.lora_dir) if args.lora_dir else None,
        lora_files=lora_files,
        progress_cb=_prog,
    )
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stage-worker"]:
        run_stage_worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
        raise SystemExit(0)
    raise SystemExit(main())
