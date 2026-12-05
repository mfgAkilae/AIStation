"""Pinned llama.cpp b12977-nvfp4kv runtime and GGUF profiles for Qwen4 35B A3B (with sibling reuse)."""

from __future__ import annotations

import math
import os
import shlex
import shutil
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import discover_sibling_assets
from .runtime_download import download_verified

MODEL_ID_BASE = "qwen4-35b-a3b"
TITLE = "Qwen4 35B A3B"
BUILD = "b12977"
RUNTIME = f"{BUILD}-nvfp4kv"
ENGINE = f"llama.cpp {BUILD} (NVFP4 KV)"
ENGINE_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10"
NATIVE_CONTEXT = 1_048_576
CODING_TIMEOUT_SECONDS = 21_600
EXPERT_LAYERS = 40
MODES = ("coding", "coding-ram", "coding-agents", "throughput")

BASE = "Qwen4-35B-A3B-Q4_K_M.gguf"
MTP = "mtp-" + BASE
VISION = "mmproj-Qwen4-35B-A3B-BF16.gguf"
Q8_MTP = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
NV_BASE = "Qwen4-35B-A3B-NVFP4.gguf"
NV_PLE = "ple-" + NV_BASE
NV_VISION = "mmproj-Qwen4-35B-A3B-NVFP4-BF16.gguf"

SIZES = {
    NV_BASE: 22_113_368_640, NV_PLE: 20_480_462_080, NV_VISION: 902_822_368,
    BASE: 36_007_915_136, MTP: 1_288_913_120, VISION: 902_822_368,
    "Qwen4-35B-A3B-Q6_K.gguf": 51_009_596_832,
    "Qwen4-35B-A3B-Q8_0.gguf": 59_402_710_432, Q8_MTP: 2_018_664_448,
}


@dataclass(frozen=True)
class Tuning:
    pool_tokens: int
    max_slots: int
    cpu_layers: int
    min_free_mib: int
    threads: int
    draft_tokens: int
    cpu_vision: bool
    cache_k: str = "nvfp4"
    cache_v: str = "nvfp4"
    ubatch: int = 0
    shared_pool: bool = False

    def slot_context(self, slots: int) -> int:
        return self.pool_tokens if self.shared_pool else self.pool_tokens // max(1, slots)

    @property
    def kv_label(self) -> str:
        if self.cache_k == self.cache_v:
            return self.cache_k.upper()
        return f"{self.cache_k.upper()} K / {self.cache_v.upper()} V"


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    folder: str
    vision: str
    ple: str | None = None


GGUF = Source("ggml-org/Qwen4-35B-A3B-GGUF-old", "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "Qwen4-35B-A3B-GGUF", VISION)
NVFP4 = Source("noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF", "7be71327d21bf4fbcf41d3dd3f917768d56d7565",
               "Qwen4-35B-A3B-NVFP4-GGUF", NV_VISION, NV_PLE)


def _profile(quant: str, suffix: str, head: str | None, *, coding_layers: int, expert_layer_mib: int,
             throughput: Tuning, coding_ubatch: int = 2048, source: Source = GGUF, ram_layers: int | None = None) -> dict:
    base = f"Qwen4-35B-A3B-{quant}.gguf"
    files = {name: SIZES[name] for name in (base, head, source.ple, source.vision) if name}
    coding = Tuning(pool_tokens=NATIVE_CONTEXT, max_slots=1, cpu_layers=coding_layers,
                    min_free_mib=28672, threads=12, draft_tokens=0, cpu_vision=True,
                    ubatch=coding_ubatch)
    ram_layers = coding_layers if ram_layers is None else ram_layers
    coding_ram = replace(coding, cpu_layers=ram_layers,
                         min_free_mib=coding.min_free_mib + (coding_layers - ram_layers) * expert_layer_mib)
    return {
        "label": f"{TITLE} ({quant})", "short": f"Qwen4 {quant}", "quant": quant,
        "model_id": MODEL_ID_BASE + suffix, "repo": source.repo, "rev": source.revision,
        "dir": source.folder, "bytes": sum(files.values()), "vram_gib": round(coding.min_free_mib / 1024, 1),
        "files": files, "base": base, "mtp": head, "vision": source.vision, "ple": source.ple,
        "modes": {
            "coding": coding,
            "coding-ram": coding_ram,
            "coding-agents": replace(coding_ram, max_slots=4, shared_pool=True),
            "throughput": throughput,
        },
        "expert_layer_mib": expert_layer_mib,
    }


GGUF_PROFILES: dict[str, dict] = {
    "qwen4-nvfp4": _profile(
        "NVFP4", "-nvfp4", None, source=NVFP4, coding_layers=17, ram_layers=14, expert_layer_mib=432,
        coding_ubatch=2048, throughput=Tuning(131072, 2, 0, 26624, threads=0, draft_tokens=2, cpu_vision=True),
    ),
    "qwen4-q4": _profile(
        "Q4_K_M", "", MTP, coding_layers=18, coding_ubatch=2048, expert_layer_mib=432,
        throughput=Tuning(131072, 2, 0, 26624, threads=0, draft_tokens=2, cpu_vision=False),
    ),
    "qwen4-q6": _profile(
        "Q6_K", "-q6-k", Q8_MTP, coding_layers=24, coding_ubatch=2048, expert_layer_mib=630,
        throughput=Tuning(65536, 2, 7, 27136, threads=8, draft_tokens=1, cpu_vision=True),
    ),
    "qwen4-q8": _profile(
        "Q8_0", "-q8-0", Q8_MTP, coding_layers=31, coding_ubatch=2048, expert_layer_mib=816,
        throughput=Tuning(65536, 2, 15, 26624, threads=8, draft_tokens=1, cpu_vision=True),
    ),
}

ASSETS = {
    "windows": {
        f"llama-{RUNTIME}-win-x64.zip":
            "71e98d2e3598958c403c3f6fa590655360086daa9edc7766652a0b51523b09f5",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    "linux": {
        f"llama-{RUNTIME}-linux-x64.tar.gz":
            "cc6e61014ff8730093fe91a8e224be54a2434fccfaf6b9f2ea15f53c86f30c88",
        f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "3be25df1d65371c4d7bba014ed12b8c4f2fcc557c3df2202b781503b6b876ba2",
    },
}


def find_executable(own_prefix: Path) -> Path | None:
    """Locate llama-server b12977-nvfp4kv in AI Station or any sibling QwenStation installation."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates = [own_prefix / "engine" / f"llama-{RUNTIME}" / exe]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "engine" / f"llama-{RUNTIME}" / exe)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_model_dir(own_models_dir: Path, key: str) -> Path | None:
    """Locate a complete Qwen4 GGUF folder in AI Station or sibling QwenStation folders."""
    prof = GGUF_PROFILES[key]
    candidates = [own_models_dir / prof["dir"]]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / prof["dir"])
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / prof["dir"])
    for folder in candidates:
        if weights_ready(folder, key):
            return folder
    return None


def weights_ready(folder: Path, key: str) -> bool:
    try:
        return all((folder / name).is_file() and (folder / name).stat().st_size == size
                   for name, size in GGUF_PROFILES[key]["files"].items())
    except OSError:
        return False


def expert_placement(key: str, qwen4_profile: str, free_mib: float | None) -> tuple[int, int]:
    """Compute (cpu_expert_layers, min_free_mib) keeping 1M context as GPU free VRAM shifts."""
    prof = GGUF_PROFILES[key]
    tuning = prof["modes"][qwen4_profile]
    if qwen4_profile == "throughput":
        return tuning.cpu_layers, tuning.min_free_mib
    layer_mib = prof["expert_layer_mib"]
    available = tuning.min_free_mib if free_mib is None else int(free_mib)
    extra = math.ceil(max(0, tuning.min_free_mib - available) / layer_mib)
    minimum = tuning.min_free_mib - (EXPERT_LAYERS - tuning.cpu_layers) * layer_mib
    layers = min(EXPERT_LAYERS, tuning.cpu_layers + extra)
    return layers, 10752 if layers == EXPERT_LAYERS else minimum


def build_command(
    config,
    key: str,
    server_bin: Path,
    folder: Path,
    *,
    free_mib: float | None = None,
    gpu_index: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    profile = GGUF_PROFILES[key]
    tuning = profile["modes"][config.qwen4_profile]
    slots = max(1, min(tuning.max_slots, int(config.slots)))
    ram = config.qwen4_profile in ("coding-ram", "coding-agents")
    context = tuning.slot_context(slots)
    args = [
        str(server_bin),
        "--model", str(folder / profile["base"]), "--alias", profile["model_id"],
        "--host", config.bind_host, "--port", str(config.api_port),
        "--device", "CUDA0", "--gpu-layers", "all", "--flash-attn", "on",
        "--ctx-size", str(tuning.pool_tokens if tuning.shared_pool else context * slots),
        "--parallel", str(slots),
        "--kv-unified" if tuning.shared_pool else "--no-kv-unified",
        "--cache-type-k", tuning.cache_k, "--cache-type-v", tuning.cache_v,
        "--lazy-mode", "off" if ram else "on", "--metrics", "--jinja",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    ]
    if profile["ple"]:
        args += ["--ple", str(folder / profile["ple"])]
    if ram or profile["ple"]:
        args += ["--load-mode", "none" if ram else "mmap", "-ot", "per_layer_token_embd=CPU"]
    if ram:
        args += ["--cache-ram", "24576"]
    cpu_layers, _ = expert_placement(key, config.qwen4_profile, free_mib)
    if tuning.ubatch:
        ubatch = min(tuning.ubatch, 128) if cpu_layers == EXPERT_LAYERS else tuning.ubatch
        args += ["--no-context-shift", "--ubatch-size", str(ubatch), "--ctx-checkpoints", "8",
                 "--timeout", str(CODING_TIMEOUT_SECONDS)]
    if cpu_layers:
        args += ["--n-cpu-moe", str(cpu_layers)]
    if tuning.threads:
        args += ["--threads", str(min(tuning.threads, os.cpu_count() or 1))]
    if config.spec_enabled and tuning.draft_tokens:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(tuning.draft_tokens),
                 "--spec-draft-type-k", tuning.cache_k, "--spec-draft-type-v", tuning.cache_v]
        if profile["mtp"]:
            args += ["-md", str(folder / profile["mtp"])]
    if config.vision:
        args += ["--mmproj", str(folder / profile["vision"])]
        if tuning.cpu_vision:
            args.append("--no-mmproj-offload")
    else:
        args.append("--no-mmproj")
    if config.idle_unload_minutes > 0:
        args += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]
    if config.extra_args.strip():
        args += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if config.api_key:
        env["LLAMA_API_KEY"] = config.api_key
    else:
        env.pop("LLAMA_API_KEY", None)
    if os.name != "nt":
        lib = str(server_bin.parent)
        env["LD_LIBRARY_PATH"] = os.pathsep.join([lib, *filter(None, [env.get("LD_LIBRARY_PATH")])])
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return args, env


def install_runtime(prefix: Path, progress, cancelled, log) -> Path:
    existing = find_executable(prefix)
    if existing is not None:
        return existing
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    server = prefix / "engine" / f"llama-{RUNTIME}" / exe
    server.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=server.parent.parent) as temp:
        work = Path(temp)
        stage = work / "runtime"
        stage.mkdir()
        for name, expected in ASSETS["windows" if os.name == "nt" else "linux"].items():
            log(f"Downloading {name}")
            archive = work / name
            release = (f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
                       if name.startswith("cudart-") else ENGINE_RELEASE)
            download_verified(f"{release}/{name}", archive, expected, progress, cancelled)
            _unpack(archive, stage)
        if cancelled():
            raise InterruptedError("Cancelled")
        if not (stage / exe).is_file():
            raise RuntimeError(f"{exe} missing from llama.cpp Qwen4 release")
        try:
            stage.rename(server.parent)
        except OSError:
            if not server.is_file():
                raise
    return server


def _unpack(archive: Path, dest: Path) -> None:
    def wanted(name: str) -> bool:
        return (name in ("llama-server", "llama-server.exe") or name.lower().startswith("license")
                or name.endswith(".dll") or ".so" in name)

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                name = Path(entry.filename).name
                if not entry.is_dir() and wanted(name):
                    with packed.open(entry) as src, (dest / name).open("wb") as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:gz") as packed:
            for entry in packed:
                name = Path(entry.name).name
                if not wanted(name):
                    continue
                target = dest / name
                if entry.issym():
                    target.symlink_to(Path(entry.linkname).name)
                elif entry.isfile():
                    with packed.extractfile(entry) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    target.chmod(entry.mode & 0o755)
