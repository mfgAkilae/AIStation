# AI Station

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/mfgakilae)

One unified desktop app and CLI for **Qwen4 35B A3B**, **Mistral 5 Nano**, **Muse Glimmer 1.5**, **GLM-5.3 Flash / Steam 320B**, **Qwen3.8 27B**, **Gemma 4**, **Inkling 2 Mini**, and arbitrary **Local GGUFs** across **Basalt**, **Strata** (AMD HIP / NVIDIA CUDA), **q27**, and **llama.cpp** (CUDA / Vulkan / ROCm) — **no Docker, no WSL, no ROCm toolkit, no Python install, and no admin rights required**.

**[Download AI Station v2.7.0](https://github.com/mfgAkilae/AIStation/releases/latest)** — per-user Windows installer (`.exe`), Linux x86_64 `.AppImage` (Ubuntu & FHS Linux), and native NixOS `flake.nix` (`nix run github:mfgAkilae/AIStation`).

---

## Adaptive routing

Use `station/auto` in an OpenAI-compatible client, or choose `station/subagent` for separate helper requests. Open **Routing** to inspect live GPU memory, desktop headroom, worker slots, queued requests, recent routing decisions and local qualifications. Expand a decision for its shortlist and ranking signals.

**Optimize → Autotune** benchmarks launch settings on the selected GPU. Automatic placement can test idle models and apply validated profiles to routed requests. Open **Measured tuning profiles** for the winning settings, measured throughput, memory headroom and quality checks. See [how tuning works and how to add LocalBench probes](docs/adaptive-routing.md#benchmark-based-autotuning).

**Optimize → Agent** runs six isolated tasks after the quick checks. Idle qualification checks loaded models in the background. The dashboard can also use existing LocalBench Challenge 2.1 results and send requests to explicitly configured inference peers. See [agent evaluation, LocalBench and multiple hosts](docs/adaptive-routing.md).

## Start with your GPU

Open **Overview** and keep **GPU: Auto (Best)** or select a specific GPU. AI Station picks a model and engine, tunes the launch settings, and checks the plan against available VRAM. If the first choice does not fit, it checks smaller alternatives. **Preset details** explains the choice. Use **Auto**, **Fastest**, **Multi Agent**, **Cybersecurity** or **Creative Writing** to preview a preset for the selected GPU. Fastest prioritizes single-session speed. Multi Agent requires two slots. The preview shows the model, context, slots and estimated VRAM. Only the start button applies settings or downloads a model.

**Automatic background VRAM & RAM parking** runs transparently — no separate mode or manual setup required. Apps connect to the same OpenAI URL and can request any installed model ID from `/v1/models` on demand. AI Station places each model on a compatible NVIDIA, AMD or Intel GPU, shares spare VRAM across cards, and automatically parks idle models in RAM instead of cold-unloading them when space is needed. Active requests stay protected. Adjust the RAM parking limit, idle park timeout and VRAM reserve in **Settings → Model & Engine → Hardware, GPU & Memory Tuning**. Headless users can still run `python run-station.py --model-pool auto` or supply a manual profile (see the [on-demand GPU guide](docs/model-pool.md)).

**Tune preset** saves a local model choice, parallel slots and context in tokens for the selected GPU and preset. Leave fields at their recommended values to keep automatic tuning. Multi Agent requires at least two slots. Saving checks the plan without interrupting the current session. **Reset to defaults** clears only this preset on this GPU.

The [GPU illustration](docs/gpu-images.md) follows the selected GPU and works offline. Known RTX 5090 subsystem IDs identify ZOTAC SOLID OC, ASUS TUF Gaming and ROG Astral boards. Water-cooled cards show animated channels. **Likely water-cooled** marks an estimate from a shared loop sensor or sustained load without fan speed. A missing fan signal can also mean a driver or fan fault.

Coolant temperatures and measured flow appear in **Telemetry** and CSV exports when available. Windows reads HWiNFO's Gadget exports and Linux reads labeled hwmon sensors. Without a flow reading the animation is illustrative. A measured 0 L/h stops it.

Choose **Start preset** to save tuning for that model and start it. The button shows the download size when files are missing. Switching presets parks idle models on that GPU in RAM for quick reloads. Use **Models** for manual selection, model profiles, local GGUFs, and advanced tuning.

**Telemetry** shows performance, slots and engine details, requests, and logs with coding agents. When multiple models are loaded simultaneously across GPUs, switch between them directly from the telemetry bar. Choose a window from 1 to 30 minutes. Move the pointer across either chart or focus it and use the arrow keys to inspect both charts at the same time. **Pause** freezes the display while collection continues. **Export CSV** saves the selected window of numeric samples with UTC timestamps. Gaps in engine data stay blank, even when GPU readings continue.

## Intelligent routing

Use `station/auto`, `station/fast`, `station/coding`, `station/reasoning`, `station/subagent` or `station/vision` in the OpenAI API with automatic placement. Copy IDs from **Settings → API & Agents**. The router combines local benchmark results with available GPUs, context, slots and worker load. See the [routing guide](docs/model-pool.md#automatic-routing) for affinity, fallback and capability limits.

Under **Settings → API & Agents**, set up to three preferred models per virtual ID, allow or restrict fallback, and assign a queue priority. AI Station registers the virtual IDs with enabled OpenCode and Pi integrations, including those used by T3 Code. Use `GET /v1/capabilities` for model limits and benchmark evidence. Inspect the last 50 routing attempts and the current queue under **Telemetry → Routing decisions & queue** or via `GET /v1/routing`.

**GPU assignment** defaults to **Auto** for new and existing profiles. AI Station prefers the largest GPU by VRAM for main requests and a second GPU for `station/subagent` when available. It can reuse a running worker or change placement when capacity, load or compatibility requires it. To enforce a single GPU, choose it in **Settings → API & Agents → Automatic model routing** and save the profile. See [GPU assignment](docs/model-pool.md#gpu-assignment) for fallback behavior.

For `station/subagent`, Auto first looks for a compatible running model with a spare slot and enough context. When a new load is needed, it can pick a smaller permitted model to stay within the target GPU's budget. Models that failed the local Agent or Quality suite rank last for helpers. When the profile names preferred models, untested alternatives rank behind them too. The automatic pool leaves an additional 1 GiB free on GPUs driving a display. The client starts each helper request.

## Benchmark and optimize

Open **Optimize** with automatic placement active. Search by model name, ID or quantization and filter by engine. The list shows the latest 4K decode rate on the selected GPU. Select all visible matches or individual models, then use **Selected** to review the batch. **Quick** sends synthetic streaming requests at roughly 4K input tokens twice, tests JSON, a tool call, multi-turn recall, code tracing, a reasoning puzzle, visible output and repetition, and measures two concurrent requests when there are enough slots. No tool is executed. **Full suite** adds ~32K and ~128K recall when context allows, then reloads the model for a 4K trial with one or two slots. This can park idle workers and leaves the temporary worker stopped. Cancel takes effect between loads, requests and stream events.

If a load or test fails, expand the error summary for the stage and suggested action. **Retry failed** reruns the same suite for affected models only. The outcome of the last manual run, including failures and models an interruption left out, stays available after a restart. The local `station.log` records the underlying error. A failed quality check is a scored result and does not trigger a retry.

In **Local history**, ✓ means passed, ✗ means a failed check, and — means unscored. Reasoning tests the order of four books. It does not report whether thinking is enabled. Reasoning, code tracing and multi-turn recall accept an unambiguous answer line with formatting or a separate explanation. JSON and tool use require the requested structure and types. The loop check looks for sustained repetition at the end of the response.

Select **Quality** for 12 additional probes in the 4K run. **Full suite** includes them in its 4K trials. Expand a history entry to inspect the four code-tracing tasks, four reasoning problems, two JSON checks and two tool calls. AI Station never executes generated code or tools. Results are small, local signals for routing and comparing engine builds.

Select **Cybersecurity** when you specifically want to benchmark models against public cybersecurity suites (**CyberMetric-80/500**, **SecQA v1/v2**, **SecEval-150**, and **CTIBench RCM/ATE/VSP/MCQ** — matching LocalBench's opt-in Cybersecurity suite). Cybersecurity tests never run by default or during idle background checks. Datasets are downloaded on demand from pinned immutable commits, verified by SHA-256 (reusing a verified LocalBench cache read-only when present), and scored for both accuracy (MCQ, multi-select, CWE, MITRE ATT&CK F1, CVSS v3.1 MAD) and over-refusal rate.

When reasoning is enabled or automatic, the stream probe allows up to 1,536 output tokens within the available context. If these run out before a visible answer, the stream check is unscored. Build comparisons require matching stream limits.

Incomplete probes and request errors are unscored. Earlier versions did not distinguish these cases from wrong answers. Their failed checks appear as unscored and no longer penalize routing. Run the models again for fresh scores. Stored history remains unchanged.

Results live in `ai-station.benchmarks.sqlite3` beside the settings file. Only model and GPU identifiers, build, configuration fingerprint, checks and measurements are stored. Each model, GPU, slot count and test size keeps its own recent results plus the latest Agent and Quality verdicts, so a large batch cannot displace other models. Missing usage or sensor readings leave gaps. Effective prefill includes request latency, power and VRAM are sampled across the whole device, and per-run acceptance uses available engine counters. Other workloads and warm caches affect comparisons.

Save a measured **Fastest** or **Multi Agent** preset on the selected GPU. Fastest estimates time for 128 tokens. Multi Agent requires a working tool call and ranks measured two-client throughput. These presets reuse saved model settings with the tested context and slots. Retest after changing settings. The planner checks fit again before saving and starting.

Enable **Recheck updated engines** for this session to check previously benchmarked models when an updated build runs idle. A comparable previous build supplies the baseline. A 10% slowdown, increase in TTFT or VRAM, or lost check flags a possible regression. Confirm with another run before using **Settings → Engine Updates → Roll Back**.

## Features

| Feature | What you get |
| :--- | :--- |
| **119 Curated Models + Any Local GGUF** | Switch between **Qwen4 35B A3B** (1M context on Blackwell **Basalt NVFP4, NVIDIA ModelOpt NVFP4 (BF16 PLE), 8-bit MXFP8, native ISTA GSQ-RCO IQ3_XXS / IQ2_S & Cybersecurity fine-tunes** — `rezraf Cyber v3`, `sergiogmn Cyber`, `Rumiii CyberDefence` in NVFP4 + ISTA — with built-in pure-Python auto-converter/splicer, cross-vendor AMD HIP / CUDA **Strata 0.2.49** `.strata` & GSQ-RCO GGUF tiers with Q8_0 PLE, or **ISTA GSQ-RCO** on `llama.cpp b13895` CUDA/Vulkan/ROCm 10.0), **Mistral 5 Nano 95B-A7B** (1M context + Pixtral Vision + MTP on **Basalt 0.10.0+ MXFP4** — Official, OpenUncensored, Heretic & Blackfrost Cyber Derisked — and **`llama.cpp b13525+`** GGUFs including Official MXFP4, Xylolabs GSQ-RCO IQ3/IQ2, Unsloth Fast UD-IQ2_XXS, Concise v2 anti-overthink, AtomicChat Uncensored, Heretic & Zapdev Cyber Derisked with 4 hardware-adapted 1-click presets), **Muse Glimmer 1.5 30B** (1M context + Vision/Video + DFlash-2 on **Basalt 0.10.0+ NVFP4** — Official, TheDrummer Amuse Glummer 30B v1, Bzzimmy Uncensored, OpenUncensored, Oblique-Abliterated, AtomicChat, plus native **Strata Glimmer** for ISTA and AtomicChat GGUFs — and **llama.cpp** GGUFs including Amuse Glummer 30B v1 Q6/Q4/IQ3/IQ2, Fast IQ3/IQ2, Fable-5.1 Coder LoRA, Heretic & CyberDefend 1.0, with 4 hardware-adapted 1-click presets), **GLM-5.3 Flash 320B A18B** (Z.ai's original model with NVIDIA NVFP4 experts) and **GLM-Steam 320B A18B v2** (native **Basalt** NVFP4 on RTX 5090 + 192–256 GB RAM), **Qwen3.8 27B** (500+ tok/s), **Gemma 4** (31B / 26B-A4B / 12B / E4B + Artemis v1.2, Sprinkle Vanilla, Heretic), and **Inkling 2 Mini** (Standard, Cybersecurity, Unbound v3.1). Drop in any local `.gguf`: a built-in pure-Python GGUF v3 header parser computes exact VRAM/KV budgets and auto-pairs compatible MTP/DFlash drafters and vision `mmproj` projectors ([MODELS.md](MODELS.md)). |
| **Hardware Auto-Tuning (`Balanced` / `Max Context` / `Max Speed`)** | Inspects your GPU(s) (NVIDIA CUDA & Blackwell `sm_120`, AMD HIP/RDNA2–4, Intel/AMD Vulkan), live free VRAM & desktop VRAM load, Host RAM, and CPU threads to auto-select the ideal model and 1-click tune context (256K–1M), KV cache, desktop VRAM reserve, slots, PLE table, and multi-GPU split for your exact PC. |
| **Pre-Launch VRAM Planner & Engine Safeguards** | Computes exact weights + KV cache fit before loading, with a live start-plan preview inside Settings. Automatically applies battle-tested engine rules: **Basalt** tensor-core batched NVFP4 KV across solo & multi-slot windows + DFlash-2 (and 8-bit MXFP8 + INT8 KV for RTX 5090 Max Precision), **Gemma 4** auto-KV that never picks FP8 (preserving full MTP acceptance), **Inkling** FP16 draft-KV pinning, and WDDM VRAM protection against shared-memory spill. |
| **Live telemetry** | Decode, prefill, KV cache, running and queued requests, and draft length alongside GPU and host readings. Includes TTFT, cache hits, speculative decoding, slot residency, engine internals, per-position draft acceptance, session analytics, and a 12-column recent-requests table. |
| **Clean Workspace & `Ctrl+K` Quick Switcher** | Streamlined **Models** workspace with single-row filtering, inline local GGUF import, a `Ctrl+K` / `⌘K` command palette to jump to any model, GPU, or action, context-aware Settings showing only the active model family first, and a zero-GPU Chromium/Edge app window (0 MiB VRAM overhead). |
| **Zero-Copy Sibling Asset Reuse** | Automatically discovers and reuses existing engines and model weights from **Qwen Station**, **Gemma Station**, **Inkling Station**, LM Studio, Hugging Face cache, and custom read-only scan folders without copying a single byte. |
| **Multi-Slot Concurrency, Vision & Subagents** | Up to **8 concurrent slots** (4 on llama.cpp) sharing a unified KV pool, multimodal vision input (including 0-VRAM host-streamed vision on `q27`), optional `main-first` subagent alias on the same loaded weights (zero extra VRAM), and optional idle VRAM unload. |
| **Opt-In Coding Agent Integration** | Strictly opt-in (`agents: []` by default) registration for **T3 Code**, **OpenCode**, **Pi**, **DeepSeek Harness**, and **VS Code Copilot** — automatically matching each family's exact reasoning levels and template quirks (including Gemma 4's canonical 2026-07-09 tool-calling template). |
| **LAN Control Plane & VRAM Lifecycle API** | Optional `--lan` sharing with Bearer authentication plus blocking `unload`, `load`, and `status` lifecycle endpoints so external orchestrators (such as ComfyUI / image generators) can cleanly coordinate shared GPU VRAM. |
| **Zero-Dependency Native Builds & Verified Updates** | Pure Python 3.10+ stdlib packaged as a native Windows installer (compiled PyInstaller bootloader + Inno Setup, `--onedir`, no admin rights) or Linux `.AppImage`, with non-destructive SHA-256 verified downloads, 1-click silent GitHub release self-updates with a proof-of-origin check, and Stable and Beta channels. |

---

## Supported Model Families & Engines

| Family | Curated Models | Engine(s) | Highlights |
| :--- | :---: | :--- | :--- |
| **Qwen4 35B A3B** | 25 | **Basalt 0.12.0** (NVFP4, **NVIDIA ModelOpt NVFP4**, **8-bit MXFP8**, **ISTA GSQ-RCO IQ3_XXS / IQ2_S** & **Cybersecurity NVFP4/ISTA** + **Looped-Qwen4 v2.2** on our 0.10.0-loop2 build) / **Strata 0.2.49** (AMD HIP & CUDA) / llama.cpp `b13895` (CUDA/Vulkan & NVFP4 KV) | Native **1M context**, Blackwell NVFP4 (**jesdga** & **NVIDIA ModelOpt BF16 PLE**), **8-bit MXFP8 Max Precision**, **ISTA GSQ-RCO** & **Cybersecurity** (`rezraf`, `sergiogmn`, `Rumiii` in NVFP4 & ISTA) on Basalt with unified **Looped-Qwen4 v2.2** (`T=2` / `T=3` / `LoopCD`), AMD Radeon HIP Strata, and `llama.cpp b13895` ISTA CUDA/Vulkan |
| **Mistral 5 Nano** | 14 | **Basalt 0.10.0+** (`mistral5` MXFP4 + MTP) / llama.cpp `b13525+` (CUDA / Vulkan / ROCm) | Mistral + NVIDIA 95B-A7B hybrid MoE (32 DeltaProduct + 8 sparse attn + 28 MoE) up to **1M context** in 6.4 GiB FP8/INT8 KV, dynamic Pixtral Vision, built-in MTP (`--spec 4`, 283–447 tok/s on RTX 5090), up to 6-GPU peer mode, 4 hardware-adapted 1-click presets (**Speed**, **Official · 1M**, **Uncensored**, **Cybersecurity**), Concise v2 anti-overthink, GSQ-RCO & Blackfrost/Zapdev Cyber Derisked (**Cyber-10 10/10, 0 refusals**) |
| **Muse Glimmer 1.5** | 33 | **Basalt 0.10.0+** (`museglimmer` NVFP4 + DFlash-2) / **Strata Glimmer** (CUDA / HIP) / llama.cpp (CUDA / Vulkan / ROCm) | Meta 30B dense hybrid SWA+global up to **1M context**, host-staged dynamic Vision + Video (0 GiB VRAM idle), INT8/FP8/FP16 KV, 4 hardware-adapted 1-click presets (**Speed**, **Official · 1M**, **Uncensored**, **Security / Red-Team**), **TheDrummer Amuse Glummer 30B v1** (direct ModelOpt NVFP4 `.basalt` pack + imatrix GGUFs), zero-copy NVFP4 shard sharing, Fable-5.1 Coder LoRA & CyberDefend 1.0 GGUF |
| **GLM-5.3 Flash / Steam 320B** | 4 | **Basalt 0.10.0-loop2** (`glm5next` NVFP4, EXL3 3.14bpw & EXL3 Hybrid v8) | The original **GLM-5.3-Flash** as a ready-made NVFP4 download (RTX 5090 + 192–256 GB RAM) and TheDrummer's **GLM-Steam-320B-A18B-v2** (320B MoE / 18B active, KDA + Sparse MLA + mHC) on RTX 5090 + 96–256 GB RAM with 1-click presets (**GLM-5.3 Flash**, **Hybrid Speed**, **Dual-GPU Peer**, **EXL3 Balanced**, **Max Precision**), Q5_K/Q6_K dense + CUDA-pinned `blk.45` MTP, CUDA graphs & Ampere/Ada EXL3 peer offload (`0.9.0-loop2+`) |
| **Qwen3.8 27B** | 6 | `q27` 0.18.1 (native Blackwell) | **500+ tok/s** decode, DSpine Block 16 / DFlash2, 262K NVFP4 KV in 100% VRAM, 0-VRAM host-streamed vision, up to 8 slots, Cyber & Uncensored variants |
| **Gemma 4** | 16 | llama.cpp `b13895` (CUDA / Vulkan / ROCm) | 31B, 26B-A4B MoE, 12B & E4B — Official, Google QAT, **Artemis v1.2**, **Sprinkle Vanilla**, **Heretic**, MTP drafters, 2026-07-09 canonical tool fix, optional 2nd-GPU split |
| **Inkling 2 Mini** | 21 | llama.cpp `b13895` (CUDA / Vulkan / ROCm) | 26.4B Looped MoE up to **1M context**, stacked `ngram-mod` + DFlash2 / DSpark, Standard, Cybersecurity & **Unbound v3.1** (Prime anti-overthink) |
| **Local GGUFs** | Unlimited | llama.cpp `b13895` (CUDA / Vulkan / ROCm) | Auto-discovered from scan folders or added inline with automatic GGUF v3 metadata, drafter & vision pairing |

See [MODELS.md](MODELS.md) for the complete catalog across all families.

---

## Engine updates

Open **Settings > App & Advanced > Engine Updates** and select **Check Engines**.
Each row shows the selected version, the latest compatible package and the download size.
Use **Install** or **Update** to select a build for the next model start. Running models
continue using their current files. **Roll Back** restores the previous selection and
turns off automatic installation for that channel.

A new engine version cannot take your models down:

- **Check before activation.** After the download, AI Station compares the new version with
  the one in use, for every installed model: programs, launch arguments and the places our
  runner scripts hook into. If something is missing, the old version stays selected and the
  row names the reason. Automatic updates skip that release until AI Station itself is newer.
- **Trial at the first start.** The first start of a model family on a new version includes
  one short test answer. If the engine fails, AI Station starts the same model on the last
  working version and says so on the dashboard. Only this family stays on the old version.
  **Try Again** in its row gives the new version another chance. Lack of memory, missing
  model files and an occupied port do not count against the engine.
- **Old versions.** Once the current version has answered a model, a dialog offers to delete
  versions that are no longer needed and remains of unfinished downloads. Nothing is deleted
  without your confirmation. The current and the previous version stay, and so does the
  version that last answered each model family. The dialog appears from 2 GB on, smaller amounts
  are listed under Engine Updates.

The check cannot see slower or worse answers. Use **Recheck updated engines** in
**Optimize** for that.

With **Check GitHub for updates** enabled, AI Station checks at startup and every 24 hours
while running. The **Auto** switch saves immediately for each channel and defaults to off.
Automatic checks install newer builds only for opted-in, installed engines. Manual checks
never install anything. The optional GitHub account also applies to engine release checks.
Package downloads and the Strata feed stay anonymous. GitHub rate limits and missing
checksums appear in the affected row.

- Basalt tracks upstream releases. Loop-enabled models use separate AI Station Loop builds.
- Strata selects Control and the matching GPU package from the same feed and activates them together.
- llama.cpp CUDA 13.5 and Vulkan use numbered rolling builds, including prereleases, for
  generic GGUF and Qwen4 ISTA. Stock builds may fall back to standard KV formats.
  Legacy Qwen4 profiles use the separate NVFP4 KV channel.
- q27 tracks Windows x64 releases. Linux q27 uses the existing OCI installer.
  Custom llama-server and q27 paths take precedence.

Downloads require SHA-256 from the publisher's GitHub release metadata or the verified
Strata feed. AI Station stages updates under `engine/updates/<channel>` in the storage
directory. Each channel has an atomic `selection.json`.
The versions in the model tables are the tested setup defaults and remain usable after rollback.
No model weights or sibling installations are replaced.

## Hardware-Ideal Default Matrix

| Detected Machine Hardware | Automatic Ideal Default | Best Alternative Picks |
| :--- | :--- | :--- |
| **32 GB Blackwell** (RTX 5090, RAM >= 32 GiB) | **`qwen4-basalt`** — Qwen4 35B A3B Basalt NVFP4 (1M ctx, tensor-core NVFP4 KV, DFlash-2, auto RAM/SSD + optional Looped-Qwen4) | **`qwen4-basalt-mxfp8`** (8-bit Max Precision on >= 64 GB RAM), `qwen38-gittensor` (500+ tok/s), `gemma4-31b-q4xl-32g` / `artemis-v1.2-q5ks-32g`, `nvfp4-dflash2-32g` |
| **32 GB Blackwell** (RTX 5090, RAM < 32 GiB) | **`qwen38-gittensor`** — Qwen3.8 27B q27 NVFP4 + DSpine (500+ tok/s, 262K, 100% VRAM) | `qwen4-ista-iq3xxs` (100% VRAM 1M Qwen4), `gemma4-31b-q4xl-32g`, `nvfp4-dflash2-32g`, `qwen4-basalt` (SSD mode) |
| **32 GB Non-Blackwell** (RTX 6000 Ada, R9700, etc.) | **`qwen4-ista-iq3xxs`** (NVIDIA/Vulkan, 100% VRAM 1M) / **`qwen4-strata-ultra`** (AMD HIP, 97.6% match) | `q4xl-dflash2-32g` (Inkling), `gemma4-31b-q4xl-32g` (chat & prose) |
| **24 GB GPU** (RTX 4090 / 3090 / RX 7900 XTX) | **`qwen4-ista-iq3xxs`** (near-BF16, ~95–100% GPU) / **`qwen4-strata-balanced`** (AMD >= 48 GB RAM) | `iq4xs-dflash2-24g` (Inkling 262K), `gemma4-26b-a4b-q4xl-24g` (chat & prose) |
| **16 GB GPU** (RX 9070 XT / RX 6800 XT / RTX 4080 / 5070 Ti / 5080) | **`qwen4-strata-compact`** (AMD HIP; RX 9070 / XT uses RDNA 4 WMMA INT8/GDN prefill, 1280 MiB Windows WDDM reserve & 2×128K Multi Agent) / **`qwen4-ista-iq3xxs`** (NVIDIA CUDA) | **`qwen4-basalt-ista-iq3xxs`** (16 GB+ Blackwell native Basalt), `qwen4-ista-iq2s`, `iq3-dflash2` (Inkling 100% VRAM) / `q2xl-dflash2-12g` (256K Long Context), `gemma4-12b-q8-16g` (chat & prose) |
| **12 GB GPU** (RTX 4070 Ti / RTX 3080 Ti / RTX 4070 / RTX 5070 / RX 6700 XT) | **`qwen4-ista-iq2s`** (calibrated CUDA/Vulkan) / **`qwen4-strata-compact`** (AMD HIP) | **`qwen4-basalt-ista-iq2s`** (12 GB+ Blackwell), `qwen4-strata-compact` (Speed / Loop T=2), `qwen4-ista-iq3xxs` (Max Precision), 1-click **Inkling 2** 12 GB profiles (`iq2-128k-dflash2` / `q2xl-dflash2-12g` / `iq3-dflash2`, 100% Loop Core on GPU), `gemma4-12b-q4xl-12g` |
| **8–10 GB GPU** | **`qwen4-ista-iq2s`** (>= 24 GB RAM, 256K via dynamic CPU MoE) / `gemma4-e4b-q8-12g` (< 24 GB RAM) | Local GGUFs, `gemma4-e4b-q8-12g` (chat & prose) |

---

## Install on Windows

Download **`AI-Station-Setup-2.7.0.exe`** (plus its `.sha256` checksum) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest) and run it. No Python install or admin rights required — the Inno Setup installer installs cleanly into `%LOCALAPPDATA%\Programs\AI Station` with Start Menu and Desktop shortcuts and supports verified 1-click silent self-updates.

Releases built from v2.5.0 on carry a signed build provenance. Check a download with `gh attestation verify <file> -R mfgAkilae/AIStation`.

Choose the update channel under **Settings → App & Advanced → Update Channel**. **Stable** offers finished releases only. **Beta** also offers test versions. Switching back to Stable keeps the installed beta until a newer stable release is available.

Before the app installs an update, it checks the SHA-256 checksum and the signed proof that this repository's release workflow built the file for exactly that version. Otherwise it refuses the update and installs nothing.

## Install on Linux (Ubuntu & NixOS)

### Ubuntu / Debian / Fedora / Arch (AppImage)

Download **`AI-Station-2.7.0-x86_64.AppImage`** (plus `.sha256`) from the [latest GitHub Release](https://github.com/mfgAkilae/AIStation/releases/latest):

```bash
chmod +x AI-Station-2.7.0-x86_64.AppImage
./AI-Station-2.7.0-x86_64.AppImage
```

On **Ubuntu 24.04+** (where `libfuse2` is not installed by default), either install `libfuse2t64` or launch once with `--appimage-extract-and-run` (in-app self-updates also extract automatically without FUSE2):

```bash
./AI-Station-2.7.0-x86_64.AppImage --appimage-extract-and-run
```

On first run it self-installs into `~/.local/share/ai-station/app` with a `~/.local/bin/ai-station` launcher and desktop menu entry (so subsequent launches need neither the AppImage nor FUSE2).

### NixOS (Recommended: Native FHS Flake)

Run directly on NixOS with full CUDA, Vulkan, and AMD HIP driver passthrough (`/run/opengl-driver/lib`) — no `nix-ld` or FUSE required:

```bash
nix run github:mfgAkilae/AIStation
```

Or add `inputs.ai-station.url = "github:mfgAkilae/AIStation";` and `inputs.ai-station.packages.x86_64-linux.default` to `environment.systemPackages`. Models and engines are stored in writable `~/.local/share/ai-station`, config in `~/.config/ai-station/ai-station.json`.

*(Alternative on NixOS: the `.AppImage` also works via `programs.nix-ld.enable = true;` or `appimage-run` / `steam-run`; both `AppRun` and the installed `~/.local/bin/ai-station` launcher automatically wire `/run/opengl-driver/lib` and FHS wrappers.)*

## Quick Start (From Source)

```bash
# Launch AI Station dashboard & auto-select the ideal model for this machine
python run-station.py

# Inspect hardware, ideal recommendation, and reused sibling assets (read-only)
python run-station.py --check

# List all 119 curated models + local GGUFs ranked for your GPU
python run-station.py --list-models

# Preview exact command & VRAM budget for any model without starting it
python run-station.py --model qwen4-basalt --dry-run
python run-station.py --model mistral5-nano-basalt --dry-run
python run-station.py --model glm-steam-320b-nvfp4 --dry-run
python run-station.py --model qwen4-basalt-mxfp8 --dry-run
python run-station.py --model qwen4-basalt-ista-iq3xxs --dry-run
python run-station.py --model qwen4-basalt-ista-iq2s --dry-run
python run-station.py --model qwen4-strata-compact --dry-run
python run-station.py --model gemma4-31b-q4xl-32g --dry-run
python run-station.py --gpu "3080 Ti" --check

# Try the full multi-GPU UI instantly without downloading models
python run-station.py --mock
```

## Convert an installed GGUF

In **Models**, select an installed GGUF and open **GGUF converter**. Review the engine choices, downloads and extra disk space. Choose **Convert to Basalt** or **Prepare for Strata**. Setup runs in the background and can be cancelled. When it finishes, select **Load Model** to switch. Your original GGUF remains available.

After an interruption, retry the conversion. AI Station can reclaim inactive scratch files it marked as its own. It leaves older unmarked files and existing conversion folders in place. If Setup reports an incomplete conversion folder, move the named folder to a backup location before retrying.

The converter supports compatible single-file **Muse Glimmer 1.5 30B** fine-tunes and selected **Qwen4 ISTA** profiles. Muse on Basalt requires Blackwell for inference. Requantizing to NVFP4 can reduce quality, particularly from a low-bit source. Strata Glimmer uses the original file in place. See [supported layouts and storage requirements](MODELS.md#gguf-converter).

## Muse Glimmer on Strata

On a 12 GB NVIDIA GPU, choose **Muse Glimmer 1.5 → Uncensored** for AtomicChat IQ3_S_RCO with one slot
and 128K context. The preset uses Strata with automatic KV placement and keeps DFlash-2 off on these cards.
The 11.14 GB IQ3_XXS is also available in the catalog. See [measurements and model IDs](MODELS.md#strata-glimmer).

```bash
python run-station.py --gpu "3080 Ti" --model muse-strata-atomic --setup
python run-station.py --gpu "3080 Ti" --model muse-strata-atomic --glimmer-kv auto
```

## Strata with OpenCode

With OpenCode registration enabled, start the Strata model to sync its limits and variants. Select
`ai-station/qwen4-35b-a3b-compact#low` for a 2,048-token thinking budget or `#budget` for 4,096.
The default remains `high` with no explicit thinking budget. Existing custom variants are preserved.

Each main and subagent slot reserves 4,096 tokens from its context for the input limit. The output
cap is one eighth of the context, with a minimum of 4,096. A 262,144-token slot therefore uses
258,048 input and 32,768 output. AI Station leaves global compaction settings alone. For a dedicated
256K Strata profile, the [Strata harness](https://github.com/Niko1221/Strata/blob/v0.2.29/terminal/strata_cli/launch/harness.py)
uses `"compaction": {"auto": true, "buffer": 123048}` to start compaction at 135,000 tokens.

## Ports & Coexistence

After a restart, AI Station checks its saved launch record against the process listening on the API port. If it cannot confirm the process identity, it treats the server as external. This includes engines left running by older versions without a creation timestamp. Stop those engines from the application that started them before switching models.

| Station | API Port | Dashboard Port | Config Folder |
| :--- | :---: | :---: | :--- |
| Qwen Station | `8000` | `8010` | `%LOCALAPPDATA%\QwenStation-q27` |
| Inkling Station | `8001` | `8011` | `%LOCALAPPDATA%\InklingStation` |
| Gemma Station | `8002` | `8012` | `%LOCALAPPDATA%\GemmaStation` |
| **AI Station** | **`8003`** | **`8013`** | **`%LOCALAPPDATA%\AIStation`** |

## Key Safety & Engineering Guarantees

- **Gemma 4 Auto-KV never picks FP8 (`f8_e4m3`)**, preserving full MTP drafter acceptance on Blackwell cards, and never passes `--reasoning-effort` to Gemma 4.
- **Gemma 4 thinking** defaults to at most 4,096 tokens on built-in thinking profiles, including local Artemis and Sprinkle GGUFs. For shorter Chat Completions and Responses requests the pool allocates at most half the requested output limit to automatic thinking. This leaves room for visible answers even when greedy decoding repeats. The completion limit, temperature and seed stay as requested. Explicit `reasoning_budget_tokens` on a request or a manual model budget takes precedence. The Custom profile allows unrestricted thinking with `reasoning_budget=-1`. Bounded thinking uses the llama.cpp host sampler.
- **Inkling 2 Mini DFlash2 & Looped-Aware 12 GB Offload** always pins draft KV to `f16/f16`, steps `ubatch 1024 -> 512` above 524K context, and on tight 12 GB cards (e.g. RTX 4070 Ti) offloads only non-looped Prelude/Coda MoE blocks (`blk.0..5`, `blk.18..23`) via `-ot` so all 12 Loop Core blocks (`blk.6..17`, 3× compute) stay 100% on GPU.
- **Basalt WDDM VRAM & multi-slot safety** uses native NVML free-VRAM probing with adaptive expert swapping (preserving ~86% GPU expert residency on 8-bit MXFP8), tensor-core batched NVFP4/INT8 KV across up to 64 slots, and unified native **Looped-Qwen4 v2.2** (`T=2` / `T=3` / `LoopCD`) across NVFP4, 8-bit MXFP8, and ISTA GSQ-RCO packs without falling back to Basalt 0.6.2.
- **Strata AMD HIP & Desktop-VRAM safety** automatically picks the matching Strata package for your GPU (RDNA 2 RX 6800 XT / 6900 XT, RDNA 3 RX 7900, Strix Halo 8060S, RDNA 4 RX 9070, or NVIDIA CUDA 12/13), runs Compact, Balanced and Ultra on the main `strata` engine with one to four slots or with Loop, reserves WDDM desktop headroom via `--vram-reserve-mib` (1280 MiB on Windows / 1024 MiB with MTP on Linux for 16 GB RX 9070 / 9070 XT), steps KV `int8 -> k8v4 -> q4_0` when free VRAM is tight, and reuses existing Strata installations zero-copy. The first start of a tier converts it locally and needs up to 6 GB of disk space plus 5 GB of headroom.
- **Basalt conversation cache** parks idle conversations in host RAM, so agents running more conversations than slots resume from cache instead of reading their whole prompt again (Qwen4 on an RTX 5090: 1.0 s instead of 4.7 s for a 38K-token follow-up with Looped-Qwen4 T=3 + LoopCD). Auto sizes it to a quarter of the RAM left beside the model and a 16 GiB OS headroom, at most 32 GiB; Basalt parks only while 2.5 GiB of physical RAM stay free. Set it in Settings or with `--basalt-conversation-cache GIB` (`0` turns it off).
- **Coding agents are strictly opt-in** (`agents: []` by default) with per-family reasoning levels and compatibility flags.
- **Zero-GPU dashboard window** runs Chromium/Edge with `--disable-gpu --disable-gpu-compositing` so the UI consumes 0 MiB of VRAM.
- **Optional GitHub account** (Settings > App & Advanced) raises the release check limit from 60 to 5,000 requests per hour. Paste a token without extra permissions or reuse your GitHub CLI login. The token is stored in Windows Credential Manager or the Linux Secret Service (`secret-tool`), is sent only to `api.github.com`, and can be changed only from the PC itself.
- **Non-destructive file safety** with SHA-256 verification and `publish_no_replace`.
- **LAN Control Plane & VRAM Lifecycle API:** When `--lan` (`"lan": true`) is enabled, both `api_port` (`8003`) and `station_port` (`8013`) bind to `0.0.0.0`. The dashboard and enabled agent configs use the primary IPv4 address when sharing on all interfaces. Select a specific interface in Settings to override the address on multi-network hosts. External coordinators (such as CharGen sharing the GPU with ComfyUI) can inspect residency and perform safe blocking unload/load cycles via `GET /api/ping`, `GET /api/lifecycle/status`, `POST /api/lifecycle/unload`, and `POST /api/lifecycle/load`. Setting `api_key` enforces `Authorization: Bearer <key>` on all remote control-plane requests (except `/api/ping`); without a key, remote host-administration routes (`/api/settings`, `/api/quit`, `/api/library/add`, `/api/setup/start`) remain loopback-only. The dashboard port rejects browser requests from other sites and unknown public host names. IP addresses, single-label names and `.local`, `.lan`, `.internal`, `.home.arpa` and `.ts.net` names work directly. List other names, such as a reverse proxy domain, comma-separated in the `AI_STATION_TRUSTED_HOSTS` environment variable.
