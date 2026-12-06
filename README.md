# AI Station

**AI Station** unifies **Qwen Station** (Qwen4 35B A3B & Qwen3.8 27B), **Gemma Station** (Gemma 4 31B / 26B-A4B / 12B / E4B + Artemis v1.2, Sprinkle Vanilla, Heretic), **Inkling Station** (Inkling 2 Mini Standard / Cyber / Unbound v3.1), and arbitrary **Local GGUFs** into a single zero-dependency desktop & CLI control plane.

- **Hardware-Ideal Default:** Automatically inspects your GPU(s) (NVIDIA CUDA, AMD/Intel Vulkan/ROCm, Blackwell `sm_120` detection) and Host RAM, pre-selecting the best default model for your exact machine.
- **Choose Anything You Want:** Switch between **48 curated models** across all 4 model families plus any local `.gguf` on disk in the unified **Model Studio**.
- **Zero-Copy Sibling Reuse:** Automatically discovers and reuses existing engines and model weights from **QwenStation**, **GemmaStation**, **InklingStation**, LM Studio, Hugging Face cache, and `E:\AI\llm` without copying a single byte.
- **Coexists Cleanly:** Runs on dedicated ports **`8003`** (OpenAI-compatible API) and **`8013`** (Dashboard) with its own `AIStation` config folder.
- **Pure Python 3.10+ Stdlib:** Zero third-party Python dependencies required at runtime.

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

## Install on Windows

Download **`AI-Station-Setup-1.0.7.exe`** (plus its `.sha256` checksum) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest) and run it. No Python install or admin rights required — it installs cleanly into `%LOCALAPPDATA%\Programs\AI Station` with Start Menu and Desktop shortcuts and supports verified 1-click self-updates.

## Install on Linux

Download **`AI-Station-1.0.7-x86_64.AppImage`** (plus `.sha256`) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest):

```bash
chmod +x AI-Station-1.0.7-x86_64.AppImage
./AI-Station-1.0.7-x86_64.AppImage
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
- **Basalt WDDM VRAM protection** caps `--expert-cache` using physical free VRAM so Windows never spills into slow shared memory.
- **Coding agents are strictly opt-in** (`agents: []` by default) with per-family compatibility flags.
- **Zero-GPU dashboard window** runs Chromium/Edge with `--disable-gpu --disable-gpu-compositing` so the UI consumes 0 MiB of VRAM.
- **Non-destructive file safety** with SHA-256 verification and `publish_no_replace`.
- **LAN Control Plane & VRAM Lifecycle API:** When `--lan` (`"lan": true`) is enabled, both `api_port` (`8003`) and `station_port` (`8013`) bind to `0.0.0.0`. External coordinators (such as CharGen sharing the GPU with ComfyUI) can inspect residency and perform safe blocking unload/load cycles via `GET /api/ping`, `GET /api/lifecycle/status`, `POST /api/lifecycle/unload`, and `POST /api/lifecycle/load`. Setting `api_key` enforces `Authorization: Bearer <key>` on all remote control-plane requests (except `/api/ping`); without a key, remote host-administration routes (`/api/settings`, `/api/quit`, `/api/library/add`, `/api/setup/start`) remain loopback-only.

See [MODELS.md](MODELS.md) for the complete catalog across all 4 families.
