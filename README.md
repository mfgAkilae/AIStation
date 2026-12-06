# AI Station

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/mfgakilae)

One single-file desktop app and CLI that unifies **Qwen4 35B A3B**, **Qwen3.8 27B**, **Gemma 4**, **Inkling 2 Mini**, and arbitrary **Local GGUFs** across **Basalt**, **q27**, and **llama.cpp** (CUDA / Vulkan / ROCm) — **no Docker, no WSL, no Python install, and no admin rights required**.

**[Download AI Station v1.0.8](https://github.com/mfgAkilae/AIStation/releases/latest)** — single-file Windows `.exe` installer and Linux x86_64 `.AppImage` with verified SHA-256 1-click self-updates.

---

## Features

| Feature | What you get |
| :--- | :--- |
| **48 Curated Models + Any Local GGUF** | Switch between **Qwen4 35B A3B** (1M context), **Qwen3.8 27B** (500+ tok/s), **Gemma 4** (31B / 26B-A4B / 12B / E4B + Artemis v1.2, Sprinkle Vanilla, Heretic), and **Inkling 2 Mini** (Standard, Cybersecurity, Unbound v3.1). Drop in any local `.gguf`: a built-in pure-Python GGUF v3 header parser computes exact VRAM/KV budgets and auto-pairs compatible MTP/DFlash drafters and vision `mmproj` projectors ([MODELS.md](MODELS.md)). |
| **Hardware-Ideal Auto-Recommendation** | Automatically inspects your GPU(s) (NVIDIA CUDA & Blackwell `sm_120`, AMD/Intel Vulkan & ROCm), live free VRAM, and Host RAM to pre-select the ideal model for your exact machine (from 8 GB cards up to 32 GB RTX 5090), with 1-click multi-GPU switching. |
| **Pre-Launch VRAM Planner & Engine Safeguards** | Computes exact weights + KV cache fit before loading, with a live start-plan preview inside Settings. Automatically applies battle-tested engine rules: **Basalt** auto INT8 batched KV for multi-slot (up to **283 tok/s** across 4 concurrent slots on RTX 5090) and NVFP4 solo, **Gemma 4** auto-KV that never picks FP8 (preserving full MTP acceptance), **Inkling** FP16 draft-KV pinning, and WDDM VRAM protection against shared-memory spill. |
| **Deep Live Telemetry Dashboard** | Live decode/prefill/KV time-series charts (`5m` / `15m` / `30m`), 6 primary KPIs (Decode speed, TTFT & Prefill, Prefix Cache Hits, Speculative Decode, KV Cache Pool, Session Volume), multi-series GPU & host telemetry (Util, Power, Temp/Fan, Clocks, PCIe I/O, VRAM breakdown, Host RAM & CPU), active slot residency, engine internals, per-position draft acceptance bars, 12-cell session analytics, and a 12-column recent-requests table. |
| **Clean Workspace & `Ctrl+K` Quick Switcher** | Streamlined **Models** workspace with single-row filtering, inline local GGUF import, a `Ctrl+K` / `⌘K` command palette to jump to any model, GPU, or action, context-aware Settings showing only the active model family first, and a zero-GPU Chromium/Edge app window (0 MiB VRAM overhead). |
| **Zero-Copy Sibling Asset Reuse** | Automatically discovers and reuses existing engines and model weights from **Qwen Station**, **Gemma Station**, **Inkling Station**, LM Studio, Hugging Face cache, and custom read-only scan folders without copying a single byte. |
| **Multi-Slot Concurrency, Vision & Subagents** | Up to **8 concurrent slots** (4 on llama.cpp) sharing a unified KV pool, multimodal vision input (including 0-VRAM host-streamed vision on `q27`), optional `main-first` subagent alias on the same loaded weights (zero extra VRAM), and optional idle VRAM unload. |
| **Opt-In Coding Agent Integration** | Strictly opt-in (`agents: []` by default) registration for **T3 Code**, **OpenCode**, **Pi**, **DeepSeek Harness**, and **VS Code Copilot** — automatically matching each family's exact reasoning levels and template quirks (including Gemma 4's canonical 2026-07-09 tool-calling template). |
| **LAN Control Plane & VRAM Lifecycle API** | Optional `--lan` sharing with Bearer authentication plus blocking `unload`, `load`, and `status` lifecycle endpoints so external orchestrators (such as ComfyUI / image generators) can cleanly coordinate shared GPU VRAM. |
| **Zero-Dependency Native Builds & Verified Updates** | Pure Python 3.10+ stdlib packaged as a single Windows `.exe` or Linux `.AppImage`, with non-destructive SHA-256 verified downloads and background GitHub release self-updates. |

---

## Supported Model Families & Engines

| Family | Curated Models | Engine(s) | Highlights |
| :--- | :---: | :--- | :--- |
| **Qwen4 35B A3B** | 5 | Basalt 0.6.2 (`station3`) / llama.cpp `b12977` | Native **1M context**, auto RAM/SSD expert placement, optional Looped-Qwen4 (`T=2` / `T=3` / `LoopCD`), smart INT8 batched multi-slot & NVFP4 solo KV |
| **Qwen3.8 27B** | 6 | `q27` 0.8.1 (native Blackwell) | **500+ tok/s** decode, DSpine Block 16 / DFlash2, 262K NVFP4 KV in 100% VRAM, 0-VRAM host-streamed vision, up to 8 slots, Cyber & Uncensored variants |
| **Gemma 4** | 16 | llama.cpp `b12910` (CUDA / Vulkan / ROCm) | 31B, 26B-A4B MoE, 12B & E4B — Official, Google QAT, **Artemis v1.2**, **Sprinkle Vanilla**, **Heretic**, MTP drafters, 2026-07-09 canonical tool fix, optional 2nd-GPU split |
| **Inkling 2 Mini** | 21 | llama.cpp `b12910` (CUDA / Vulkan / ROCm) | 26.4B Looped MoE up to **1M context**, stacked `ngram-mod` + DFlash2 / DSpark, Standard, Cybersecurity & **Unbound v3.1** (Prime anti-overthink) |
| **Local GGUFs** | Unlimited | llama.cpp `b12910` (CUDA / Vulkan / ROCm) | Auto-discovered from scan folders or added inline with automatic GGUF v3 metadata, drafter & vision pairing |

See [MODELS.md](MODELS.md) for the complete catalog across all families.

---

## Hardware-Ideal Default Matrix

| Detected Machine Hardware | Automatic Ideal Default | Best Alternative Picks |
| :--- | :--- | :--- |
| **32 GB Blackwell** (RTX 5090, RAM >= 32 GiB) | **`qwen4-basalt`** — Qwen4 35B A3B Basalt NVFP4 (1M ctx, 4 slots, auto RAM/SSD + optional Looped-Qwen4) | `qwen38-gittensor` (500+ tok/s), `gemma4-31b-q4xl-32g` / `artemis-v1.2-q5ks-32g`, `nvfp4-dflash2-32g` |
| **32 GB Blackwell** (RTX 5090, RAM < 32 GiB) | **`qwen38-gittensor`** — Qwen3.8 27B q27 NVFP4 + DSpine (500+ tok/s, 262K, 100% VRAM) | `gemma4-31b-q4xl-32g`, `nvfp4-dflash2-32g`, `qwen4-basalt` (SSD mode) |
| **32 GB Non-Blackwell** (RTX 6000 Ada, etc.) | **`gemma4-31b-q4xl-32g`** — Gemma 4 31B UD-Q4_K_XL + MTP Q8 (256K) | `q4xl-dflash2-32g`, `qwen4-q4` (NVIDIA) |
| **24 GB GPU** (RTX 4090 / 3090 / RX 7900 XTX) | **`gemma4-26b-a4b-q4xl-24g`** — Gemma 4 26B-A4B MoE UD-Q4_K_XL + MTP Q8 (256K F16 KV) | `iq4xs-dflash2-24g`, `gemma4-31b-qat-24g`, `qwen4-q4` (NVIDIA) |
| **16 GB GPU** (RX 6800 XT / RTX 4080 / 5080) | **`iq3-dflash2`** — Inkling 2 Mini UD-IQ3_XXS + DFlash2 Q4 (64K) | `gemma4-12b-q8-16g`, `gemma4-26b-a4b-iq3-16g` |
| **12 GB GPU** (RTX 3080 Ti / RTX 4070 / RX 6700 XT) | **`gemma4-12b-q4xl-12g`** — Gemma 4 12B UD-Q4_K_XL + MTP Q8 (128K F16 KV) | `q2xl-dflash2-12g`, `gemma4-e4b-q8-12g` |
| **8–10 GB GPU** | **`gemma4-e4b-q8-12g`** — Gemma 4 E4B Q8_0 + MTP Q8 (131K, ~4.8 GiB VRAM) | Local GGUFs |

---

## Install on Windows

Download **`AI-Station-Setup-1.0.8.exe`** (plus its `.sha256` checksum) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest) and run it. No Python install or admin rights required — it installs cleanly into `%LOCALAPPDATA%\Programs\AI Station` with Start Menu and Desktop shortcuts and supports verified 1-click self-updates.

## Install on Linux

Download **`AI-Station-1.0.8-x86_64.AppImage`** (plus `.sha256`) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest):

```bash
chmod +x AI-Station-1.0.8-x86_64.AppImage
./AI-Station-1.0.8-x86_64.AppImage
```

On first run it self-installs into `~/.local/share/ai-station/app` with a `~/.local/bin/ai-station` launcher and desktop menu entry.

## Quick Start (From Source)

```bash
# Launch AI Station dashboard & auto-select the ideal model for this machine
python run-station.py

# Inspect hardware, ideal recommendation, and reused sibling assets (read-only)
python run-station.py --check

# List all 48 curated models + local GGUFs ranked for your GPU
python run-station.py --list-models

# Preview exact command & VRAM budget for any model without starting it
python run-station.py --model qwen4-basalt --dry-run
python run-station.py --model gemma4-31b-q4xl-32g --dry-run
python run-station.py --gpu "3080 Ti" --check

# Try the full multi-GPU UI instantly without downloading models
python run-station.py --mock
```

## Ports & Coexistence

| Station | API Port | Dashboard Port | Config Folder |
| :--- | :---: | :---: | :--- |
| Qwen Station | `8000` | `8010` | `%LOCALAPPDATA%\QwenStation-q27` |
| Inkling Station | `8001` | `8011` | `%LOCALAPPDATA%\InklingStation` |
| Gemma Station | `8002` | `8012` | `%LOCALAPPDATA%\GemmaStation` |
| **AI Station** | **`8003`** | **`8013`** | **`%LOCALAPPDATA%\AIStation`** |

## Key Safety & Engineering Guarantees

- **Gemma 4 Auto-KV never picks FP8 (`f8_e4m3`)**, preserving full MTP drafter acceptance on Blackwell cards, and never passes `--reasoning-effort` to Gemma 4.
- **Inkling 2 Mini DFlash2** always pins draft KV to `f16/f16` and steps `ubatch 1024 -> 512` above 524K context.
- **Basalt WDDM VRAM protection** caps `--expert-cache` using physical free VRAM so Windows never spills into slow shared memory, and switches automatically to `--kv int8` batched mode when `slots > 1`.
- **Coding agents are strictly opt-in** (`agents: []` by default) with per-family reasoning levels and compatibility flags.
- **Zero-GPU dashboard window** runs Chromium/Edge with `--disable-gpu --disable-gpu-compositing` so the UI consumes 0 MiB of VRAM.
- **Non-destructive file safety** with SHA-256 verification and `publish_no_replace`.
- **LAN Control Plane & VRAM Lifecycle API:** When `--lan` (`"lan": true`) is enabled, both `api_port` (`8003`) and `station_port` (`8013`) bind to `0.0.0.0`. External coordinators (such as CharGen sharing the GPU with ComfyUI) can inspect residency and perform safe blocking unload/load cycles via `GET /api/ping`, `GET /api/lifecycle/status`, `POST /api/lifecycle/unload`, and `POST /api/lifecycle/load`. Setting `api_key` enforces `Authorization: Bearer <key>` on all remote control-plane requests (except `/api/ping`); without a key, remote host-administration routes (`/api/settings`, `/api/quit`, `/api/library/add`, `/api/setup/start`) remain loopback-only.
