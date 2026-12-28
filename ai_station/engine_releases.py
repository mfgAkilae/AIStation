"""Discover verified x64 runtime packages from the publishers' release feeds."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

from . import updater

WIN = os.name == "nt"
PLATFORM = "windows" if WIN else "linux"
SUFFIX = "zip" if WIN else "tar.gz"
SEMVER = r"\d+\.\d+\.\d+"
STRATA = "Niko1221/Strata"


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str
    size: int

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Release:
    version: str
    assets: tuple[Asset, ...]


def numbers(version: str) -> tuple[int, ...]:
    return tuple(map(int, re.findall(r"\d+", version)))


def _json(url: str, digest: str = "", *, account=None):
    with updater.open_release_api(url, {}, account) as response:
        raw = response.read(8 * 1024 * 1024)
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Invalid release feed SHA-256")
    return json.loads(raw)


def _asset(repo: str, release: dict, name: str) -> Asset:
    item = next((a for a in release["assets"] if a["name"] == name), None)
    if not item:
        raise ValueError(f"Missing release asset {name}")
    digest = str(item.get("digest") or "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError(f"Missing SHA-256 for {name}")
    url = f"https://github.com/{repo}/releases/download/{release['tag_name']}/{name}"
    return Asset(url, digest[7:], int(item["size"]))


def _latest(repo: str, account=None) -> dict:
    release = _json(f"https://api.github.com/repos/{repo}/releases/latest", account=account)
    if release.get("draft") or release.get("prerelease") or not re.fullmatch("v" + SEMVER, release["tag_name"]):
        raise ValueError(f"No stable release for {repo}")
    return release


def basalt_release(account=None) -> Release:
    repo = "jesdga95/basalt"
    release = _latest(repo, account)
    tag = release["tag_name"]
    asset = _asset(repo, release, f"basalt-{tag}-{PLATFORM}-x64.{SUFFIX}")
    return Release(tag[1:], (asset,))


def loop_release(account=None) -> Release:
    repo = "mfgAkilae/AIStation"
    releases = _json(f"https://api.github.com/repos/{repo}/releases?per_page=100", account=account)
    builds = [r for r in releases if not r.get("draft") and not r.get("prerelease")
              and re.fullmatch(r"runtime-basalt-" + SEMVER + r"-loop\d+", r["tag_name"])]
    for release in sorted(builds, key=lambda r: numbers(r["tag_name"]), reverse=True):
        version = release["tag_name"].removeprefix("runtime-basalt-")
        name = f"basalt-{version}-{PLATFORM}-x64.{SUFFIX}"
        try:
            asset = _asset(repo, release, name)
        except ValueError:
            continue
        if asset.size > 0:
            return Release(version, (asset,))
    raise ValueError("No compatible Basalt Loop release")


def q27_release(account=None) -> Release:
    repo = "mkyt/qwen3-27b-5090"
    release = _latest(repo, account)
    tag = release["tag_name"]
    return Release(tag[1:], (_asset(repo, release, f"qwen3-27b-5090-{tag}-windows-x64.zip"),))


def nvfp4_release(account=None) -> Release:
    """Only the custom build has the KV formats required by legacy Qwen4 profiles."""
    tail = ("win" if WIN else "linux") + "-x64." + SUFFIX
    builds = []
    for repo in ("mfgAkilae/AIStation", "mfgAkilae/QwenStation"):
        releases = _json(f"https://api.github.com/repos/{repo}/releases?per_page=100", account=account)
        for release in releases:
            if release.get("draft") or not re.fullmatch(r"[a-zA-Z0-9._-]+", release["tag_name"]):
                continue
            for item in release["assets"]:
                match = re.fullmatch(r"llama-(b\d+)-nvfp4kv-" + re.escape(tail), item["name"])
                if match:
                    builds.append((match[1], repo, release, item["name"]))
        if builds:
            break
    if not builds:
        raise ValueError("No compatible NVFP4 KV build")
    tag, repo, release, name = max(builds, key=lambda b: numbers(b[0]))
    upstream = "ggml-org/llama.cpp"
    runtime = _json(f"https://api.github.com/repos/{upstream}/releases/tags/{tag}", account=account)
    if runtime["tag_name"] != tag:
        raise ValueError("Mismatched CUDA build")
    cuda = ("cudart-llama-bin-win-cuda-13.5-x64.zip" if WIN
            else f"cudart-llama-{tag}-bin-ubuntu-cuda-13.5-x64.tar.gz")
    return Release(tag, (_asset(repo, release, name), _asset(upstream, runtime, cuda)))


def llama_release(backend: str, releases: list[dict]) -> Release:
    # Upstream marks numbered rolling builds as prereleases. Ignore drafts, unrelated
    # tags and builds still uploading the required server / CUDA runtime pair.
    repo = "ggml-org/llama.cpp"
    plat = "win" if WIN else "ubuntu"
    builds = [r for r in releases if not r.get("draft") and re.fullmatch(r"b\d+", r["tag_name"])]
    for release in sorted(builds, key=lambda r: numbers(r["tag_name"]), reverse=True):
        tag = release["tag_name"]
        if backend == "cuda":
            flavor = "cuda-13.5"
        elif backend == "rocm":
            flavor = "rocm-10.0"
        else:
            flavor = "vulkan"
        tail = f"bin-{plat}-{flavor}-x64.{SUFFIX}"
        names = [f"llama-{tag}-{tail}"]
        if backend == "cuda":
            names.append(f"cudart-llama-{'' if WIN else tag + '-'}{tail}")
        try:
            return Release(tag, tuple(_asset(repo, release, n) for n in names))
        except ValueError:
            continue
    raise ValueError(f"No complete SHA-256 verified llama.cpp {backend} build")


def strata_release(pkg: dict, account=None) -> Release:
    release = _latest(STRATA, account)
    feed = _asset(STRATA, release, "strata-feed.json")
    data = _json(feed.url, feed.sha256)
    platform = pkg["platform_tag"]
    ctrl = data["control"]
    control = next((p for p in ctrl["packages"] if p["platform"] == platform), None)
    # The feed can keep older versions. AMD on Windows has one package without a variant for all cards.
    def variant() -> str:
        return "" if pkg["backend"] == "hip" and platform.startswith("windows") else pkg["variant"]

    candidates = [p for p in data["shape_engines"]["packages"]
                  if p["platform"] == platform and p["shape"] == "q4_lite"
                  and p["backend"] == pkg["backend"] and p["variant"] == variant()
                  and re.fullmatch(SEMVER, str(p.get("version") or ""))]
    shape = max(candidates, key=lambda p: numbers(p["version"]), default=None)
    if not control or not shape:
        raise ValueError("No Strata package for this GPU")
    version, engine = ctrl["version"], shape["version"]
    if not all(re.fullmatch(SEMVER, v) for v in (version, engine)):
        raise ValueError("Invalid Strata version")
    assets = []
    for item, name in (
        (control, f"strata-control-{version}-{platform}.{SUFFIX}"),
        (shape, "-".join(filter(None, ("strata-q4-lite", engine, platform, pkg["backend"], variant()))) + ".tar.gz"),
    ):
        url = item["url"]
        if url == name:
            url = feed.url.rsplit("/", 1)[0] + "/" + name
        base = f"https://github.com/{STRATA}/releases/download/v"
        if not re.fullmatch(re.escape(base) + SEMVER + "/" + re.escape(name), url):
            raise ValueError("Unexpected Strata download URL")
        if not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]):
            raise ValueError("Invalid Strata SHA-256")
        assets.append(Asset(url, item["sha256"], int(item["size"])))
    return Release(f"{version}-{engine}", tuple(assets))
